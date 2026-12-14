# Train InfectionGNN with chronological splits and temporal cross-validation.

import argparse
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import NeighborLoader

from epidemic_contact.config import RUNS_DIR
from epidemic_contact.config_loader import apply_yaml_defaults
from epidemic_contact.legacy.metrics.evaluate import (
    aggregate_fold_metrics,
    calendar_window_splits,
    compute_metrics,
    compute_pos_weight,
    print_cv_summary,
    print_metrics,
    sliding_calendar_splits,
    sliding_window_splits,
)
from epidemic_contact.legacy.metrics.plots import save_all_plots, save_learning_curve_plot
from epidemic_contact.models.gnn import InfectionGNN

GNN_DIR = RUNS_DIR / "gnn"


class FocalBCELoss(torch.nn.Module):
    def __init__(self, gamma: float, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma      = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F
        bce          = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        probs        = torch.sigmoid(logits)
        p_t          = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        return (focal_weight * bce).mean()


def get_run_dir(run_name: str | None) -> Path:
    if run_name:
        run_dir = GNN_DIR / run_name
        if not run_dir.exists():
            raise FileNotFoundError(
                f"Run '{run_name}' not found in {GNN_DIR}.\n"
                f"Available runs: {[d.name for d in GNN_DIR.iterdir() if d.is_dir()] if GNN_DIR.exists() else []}"
            )
        return run_dir
    if not GNN_DIR.exists() or not any(GNN_DIR.iterdir()):
        raise FileNotFoundError(
            f"No runs found in {GNN_DIR}.\n"
            "First run: uv run python -m epidemic_contact.legacy.gnn.build_graph --config configs/gnn/peak_2020_base.yaml"
        )
    return sorted(GNN_DIR.iterdir(), key=lambda d: d.stat().st_mtime)[-1]


def train_epoch(
    model: InfectionGNN,
    loader: NeighborLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches  = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits = model(batch.x, batch.edge_index, getattr(batch, "edge_attr", None))
        target_logits = logits[:batch.batch_size]
        target_labels = batch.y[:batch.batch_size].float()
        loss = criterion(target_logits, target_labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: InfectionGNN,
    data,
    mask: torch.Tensor,
) -> dict:
    model.eval()
    cpu_model = model.cpu()
    data_cpu  = data.cpu()

    logits = cpu_model(data_cpu.x, data_cpu.edge_index, getattr(data_cpu, "edge_attr", None))
    proba  = torch.sigmoid(logits[mask]).numpy()
    labels = data_cpu.y[mask].numpy()

    return compute_metrics(proba, labels)


def save_results(
    args,
    data,
    fold_metrics: list[dict],
    fold_infos: list[dict],
    run_dir: Path,
) -> None:
    import json
    from datetime import datetime

    n_folds = len(fold_metrics)
    agg     = aggregate_fold_metrics(fold_metrics) if n_folds > 1 else None
    _skip   = {"proba", "labels", "_train_mask", "_test_mask"}

    output = {
        "model":     "InfectionGNN",
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data": {
            "n_nodes":        data.num_nodes,
            "n_edges":        data.edge_index.shape[1],
            "node_features":  data.x.shape[1],
            "infected_total": int(data.y.sum().item()),
            "infected_pct":   round(100 * data.y.float().mean().item(), 2),
        },
        "hyperparameters": {
            "hidden_dim":  args.hidden_dim,
            "n_layers":    args.n_layers,
            "conv_type":   args.conv_type,
            "dropout":     args.dropout,
            "lr":          args.lr,
            "epochs":      args.epochs,
            "batch_size":  args.batch_size,
            "train_ratio": args.train_ratio,
            "cv_folds":    n_folds,
            "focal_gamma": args.focal_gamma,
        },
        "folds": [
            {
                "fold":          fi["fold"],
                "n_train":       fi["n_train"],
                "n_test":        fi["n_test"],
                "train_until":   fi["t_train_end"],
                "test_until":    fi["t_test_end"],
                "infected_train": int(data.y[fi["_train_mask"]].sum().item()) if "_train_mask" in fi else None,
                "infected_test":  int(data.y[fi["_test_mask"]].sum().item())  if "_test_mask"  in fi else None,
                "metrics":       {k: round(v, 6) for k, v in m.items() if k not in _skip and isinstance(v, float)},
            }
            for m, fi in zip(fold_metrics, fold_infos)
        ],
    }
    if agg:
        output["aggregated"] = {k: round(v, 6) for k, v in agg.items() if isinstance(v, float)}

    out = run_dir / "results.json"
    out.write_text(json.dumps(output, indent=2))
    print(f"✓ Saved results to {out}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Train a GNN to predict diagnoses using a temporal split",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
  uv run python -m epidemic_contact.legacy.gnn.train --config configs/gnn/peak_2020_base.yaml
  uv run python -m epidemic_contact.legacy.gnn.train --run peak_2020_base
  uv run python -m epidemic_contact.legacy.gnn.train --run peak_2020_base --epochs 100 --conv-type sage
""",
    )
    p.add_argument("--config",      type=str,   default=None, metavar="YAML",
                   help="YAML configuration file (configs/gnn/*.yaml)")
    p.add_argument("--run",         type=str,   default=None, metavar="EXPERIMENT",
                   help="GNN experiment under output/runs/gnn/ (default: latest)")
    p.add_argument("--graph-run",   type=str,   default=None, metavar="EXPERIMENT",
                   help="Run containing graph_pyg.pt if different from --run (e.g. for warm starts)")
    p.add_argument("--hidden-dim",  type=int,   default=64)
    p.add_argument("--n-layers",    type=int,   default=2)
    p.add_argument("--conv-type",   type=str,   default="gcn", choices=["gcn", "sage", "gat"])
    p.add_argument("--n-heads",     type=int,   default=4,
                   help="GATv2 attention heads (ignored for gcn/sage, default: 4)")
    p.add_argument("--edge-dim",    type=int,   default=0,
                   help="Edge feature dimension for GATv2 (0 disables edge features, default: 0)")
    p.add_argument("--dropout",     type=float, default=0.1)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--epochs",      type=int,   default=50)
    p.add_argument("--batch-size",  type=int,   default=2048)
    p.add_argument("--train-ratio", type=float, default=0.7,
                   help="Minimum training fraction for fold 0 (default: 0.7)")
    p.add_argument("--cv-folds",   type=int,   default=4,
                   help="Number of temporal folds (1 for a single split, default: 4)")
    p.add_argument("--patience",    type=int,   default=20,
                   help="Stop after this many epochs without improvement in (AUC+AP)/2 (0 disables, default: 20)")
    p.add_argument("--focal-gamma", type=float, default=0.0,
                   help="Focal loss γ (0 uses BCEWithLogitsLoss, 2 enables stronger focusing, default: 0)")
    p.add_argument("--warm-start", action="store_true",
                   help="Initialize each fold from the previous fold's weights (expanding window)")
    p.add_argument("--window-days",        type=int, default=0,
                   help="Test window length in days (0 uses the standard fold split)")
    p.add_argument("--initial-train-days", type=int, default=14,
                   help="Minimum initial training window in days (default: 14)")
    p.add_argument("--train-days",  type=int, default=0,
                   help="Fixed training window in days (0 uses an expanding window)")
    p.add_argument("--slide-days",  type=int, default=0,
                   help="Sliding window step in days (default: same as --window-days)")
    p.add_argument("--no-bidir",   action="store_true",
                   help="Disable reverse message passing")
    p.add_argument("--no-plot",    action="store_true")
    p.add_argument("--cpu",        action="store_true")

    pre, _ = p.parse_known_args()
    if pre.config:
        apply_yaml_defaults(p, pre.config)

    return p.parse_args()


def run(args: "argparse.Namespace") -> float:
    experiment_name = args.run or getattr(args, "experiment", None)
    graph_run_name  = getattr(args, "graph_run", None)

    graph_source = graph_run_name or experiment_name
    graph_dir    = get_run_dir(graph_source)
    graph_path   = graph_dir / "graph_pyg.pt"

    run_dir = GNN_DIR / experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)

    if not graph_path.exists():
        raise FileNotFoundError(
            f"Graph not found at {graph_path}\n"
            f"First run:\n"
            f"  uv run python -m epidemic_contact.legacy.gnn.build_graph --config configs/gnn/{graph_dir.name}.yaml"
        )

    print(f"\n{'='*60}")
    print(f"GNN training — {run_dir.name}")
    print(f"{'='*60}")

    data = torch.load(graph_path, weights_only=False)
    print(f"✓ Loaded graph with {data.num_nodes:,} nodes and {data.edge_index.shape[1]:,} edges")
    print(f"  Node features: {data.x.shape[1]}  |  Positive labels: {data.y.sum().item():,}")

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"  Device : {device}")

    if args.train_days > 0 and args.window_days > 0:
        slide = args.slide_days if args.slide_days > 0 else args.window_days
        splits = sliding_calendar_splits(
            data.first_contact_time, data.num_nodes,
            args.train_days, args.window_days, slide,
        )
        print(f"\n  Sliding calendar CV : {len(splits)} fold(s)  "
              f"(train={args.train_days}d, test={args.window_days}d, step={slide}d)")
    elif args.window_days > 0:
        splits = calendar_window_splits(
            data.first_contact_time, data.num_nodes,
            args.window_days, args.initial_train_days,
        )
        print(f"\n  Calendar window CV : {len(splits)} fold(s)  "
              f"(window={args.window_days}d, initial_train={args.initial_train_days}d)")
    else:
        splits = sliding_window_splits(
            data.first_contact_time, data.num_nodes, args.cv_folds, args.train_ratio,
        )
        print(f"\n  Sliding window CV : {len(splits)} fold(s)  "
              f"(train_ratio={args.train_ratio}, cv_folds={args.cv_folds})")
    if args.cv_folds > 1:
        if args.warm_start:
            print("  ★  Warm start enabled. Each fold inherits the previous fold's weights.")
        else:
            print("  Initializing and training a new GNN for each fold.")

    fold_metrics: list[dict] = []
    fold_infos:   list[dict] = []
    best_model_state = None

    for train_mask, test_mask, fold_info in splits:
        fi = fold_info
        print(f"\n{'='*60}")
        print(f"Fold {fi['fold']+1}/{fi['n_folds']}  —  "
              f"Train through {fi['t_train_end']}  |  Test through {fi['t_test_end']}")
        print(f"  Train: {train_mask.sum().item():,} nodes  "
              f"({data.y[train_mask].sum().item():,} positives)")
        print(f"  Test:  {test_mask.sum().item():,} nodes  "
              f"({data.y[test_mask].sum().item():,} positives)")

        if data.y[test_mask].sum().item() == 0:
            print("  ⚠  No positives in the test set. Skipping this fold.")
            continue

        model = InfectionGNN(
            in_channels=data.x.shape[1],
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
            conv_type=args.conv_type,
            dropout=args.dropout,
            n_heads=args.n_heads,
            edge_dim=args.edge_dim,
            bidir=not args.no_bidir,
        ).to(device)
        if args.warm_start and best_model_state is not None:
            model.load_state_dict(best_model_state)
            print(f"  ★ Warm start: loaded weights from fold {fi['fold']}")

        pos_weight = compute_pos_weight(data.y[train_mask]).to(device)
        if args.focal_gamma > 0:
            criterion = FocalBCELoss(gamma=args.focal_gamma, pos_weight=pos_weight)
            print(f"  Loss : FocalBCELoss (γ={args.focal_gamma}, pos_weight={pos_weight.item():.1f})")
        else:
            criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            print(f"  Loss : BCEWithLogitsLoss (pos_weight={pos_weight.item():.1f})")
        optimizer  = torch.optim.Adam(model.parameters(), lr=args.lr)

        train_loader = NeighborLoader(
            data,
            num_neighbors=[15, 10],
            batch_size=args.batch_size,
            input_nodes=train_mask,
            shuffle=True,
        )

        print(f"\n{'─'*72}")
        print(f"{'Epoch':>6}  {'Train Loss':>12}  {'Test AUC':>10}  {'Test AP':>10}  {'Score':>10}")
        print(f"{'─'*72}")

        best_score  = 0.0
        best_epoch  = 0
        best_state  = None
        curve_data  = {"epochs": [], "loss": [], "eval_epochs": [], "auc": [], "ap": []}

        for epoch in range(1, args.epochs + 1):
            model = model.to(device)
            loss  = train_epoch(model, train_loader, optimizer, criterion, device)
            curve_data["epochs"].append(epoch)
            curve_data["loss"].append(loss)

            if epoch % 5 == 0 or epoch == 1:
                metrics = evaluate(model, data, test_mask)
                auc   = metrics["auc"]
                ap    = metrics["ap"]
                score = (auc + ap) / 2.0
                curve_data["eval_epochs"].append(epoch)
                curve_data["auc"].append(float(auc))
                curve_data["ap"].append(float(ap))

                improved = not np.isnan(score) and score > best_score
                marker   = " ★" if improved else ""
                print(f"{epoch:>6}  {loss:>12.4f}  {auc:>10.4f}  {ap:>10.4f}  {score:>10.4f}{marker}")

                if improved:
                    best_score = score
                    best_epoch = epoch
                    best_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}
                elif args.patience > 0 and (epoch - best_epoch) >= args.patience:
                    print(f"\n  → Early stopping after {epoch - best_epoch} epochs without improvement "
                          f"(patience={args.patience})\n"
                          f"    Best (AUC+AP)/2 = {best_score:.4f} at epoch {best_epoch}")
                    break

                model = model.to(device)
            else:
                print(f"{epoch:>6}  {loss:>12.4f}")

        if best_state is not None:
            model.load_state_dict(best_state)

        final = evaluate(model, data, test_mask)
        print(f"\n{'='*50}")
        print_metrics(final)
        print(f"{'='*50}")

        if not args.no_plot:
            save_learning_curve_plot(curve_data, fi, run_dir)

        fi["_train_mask"] = train_mask
        fi["_test_mask"]  = test_mask

        fold_metrics.append(final)
        fold_infos.append(fi)
        best_model_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}

    if not fold_metrics:
        raise RuntimeError("No usable folds. Check the input data.")

    if args.cv_folds > 1:
        agg = aggregate_fold_metrics(fold_metrics)
        print_cv_summary(agg, len(fold_metrics))

    last_fi = fold_infos[-1]
    t_split_str = f"{last_fi['t_train_end']} (fold {last_fi['fold']})"
    all_proba  = np.concatenate([m["proba"]  for m in fold_metrics if "proba"  in m])
    all_labels = np.concatenate([m["labels"] for m in fold_metrics if "labels" in m])
    if len(all_proba) > 0:
        np.savez(run_dir / "fold_probas.npz", proba=all_proba, labels=all_labels)
        print(f"✓ Saved pooled probabilities to {run_dir / 'fold_probas.npz'}")

    if not args.no_plot and len(all_proba) > 0:
        from epidemic_contact.legacy.metrics.evaluate import compute_metrics
        global_metrics = compute_metrics(all_proba, all_labels)
        save_all_plots(all_proba, all_labels, global_metrics, "InfectionGNN", t_split_str, run_dir)

    save_results(args, data, fold_metrics, fold_infos, run_dir)

    if best_model_state is not None:
        model_path = run_dir / "gnn_model.pt"
        torch.save(best_model_state, model_path)
        print(f"✓ Saved the final fold model to {model_path}")

    return float(np.mean([m["ap"] for m in fold_metrics]))


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
