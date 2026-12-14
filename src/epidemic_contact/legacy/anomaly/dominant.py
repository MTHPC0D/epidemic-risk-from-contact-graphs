# DOMINANT uses a GCN encoder and separate decoders for node attributes and graph structure.

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, ModuleList, RMSNorm
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GCNConv
from torch_geometric.utils import negative_sampling

from epidemic_contact.config import RUNS_DIR
from epidemic_contact.config_loader import apply_yaml_defaults
from epidemic_contact.legacy.metrics.evaluate import (
    aggregate_fold_metrics,
    compute_metrics,
    print_cv_summary,
    print_metrics,
    sliding_window_splits,
)
from epidemic_contact.legacy.metrics.plots import save_all_plots

GNN_DIR = RUNS_DIR / "gnn"

STRUCT_EVAL_CHUNK = 500_000

N_MANUAL_FEATURES = 6


class DominantEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int, n_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        dims = [in_channels] + [hidden_dim] * n_layers
        self.convs   = ModuleList([GCNConv(dims[i], dims[i + 1]) for i in range(n_layers)])
        self.norms   = ModuleList([RMSNorm([hidden_dim]) for _ in range(n_layers)])
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, edge_index)
            x = norm(x)
            x = F.relu(x)
            if self.training and self.dropout > 0:
                x = F.dropout(x, p=self.dropout, training=True)
        return x


class DominantModel(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int, n_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.encoder      = DominantEncoder(in_channels, hidden_dim, n_layers, dropout)
        self.attr_decoder = Linear(hidden_dim, in_channels)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.encoder(x, edge_index)

    def decode_attr(self, z: torch.Tensor) -> torch.Tensor:
        return self.attr_decoder(z)

    def decode_struct(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid((z[edge_index[0]] * z[edge_index[1]]).sum(dim=-1))

    def __repr__(self) -> str:
        return (
            f"DominantModel("
            f"in={self.attr_decoder.out_features}, "
            f"hidden={self.attr_decoder.in_features}, "
            f"layers={len(self.encoder.convs)})"
        )


def train_epoch(
    model: DominantModel,
    loader: NeighborLoader,
    optimizer: torch.optim.Optimizer,
    alpha: float,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches  = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        z = model.encode(batch.x, batch.edge_index)

        bs        = batch.batch_size
        z_seed    = z[:bs]
        x_seed    = batch.x[:bs]

        x_hat_seed = model.decode_attr(z_seed)
        attr_loss  = F.mse_loss(x_hat_seed, x_seed)

        src_is_seed = batch.edge_index[0] < bs
        pos_ei      = batch.edge_index[:, src_is_seed]

        if pos_ei.size(1) > 0:
            pos_scores = model.decode_struct(z, pos_ei)
            pos_loss   = F.binary_cross_entropy(
                pos_scores,
                torch.ones(pos_ei.size(1), device=device),
            )
            neg_ei = negative_sampling(
                batch.edge_index,
                num_nodes=batch.num_nodes,
                num_neg_samples=pos_ei.size(1),
                force_undirected=False,
            )
            neg_scores = model.decode_struct(z, neg_ei)
            neg_loss   = F.binary_cross_entropy(
                neg_scores,
                torch.zeros(neg_ei.size(1), device=device),
            )
            struct_loss = (pos_loss + neg_loss) / 2.0
        else:
            struct_loss = torch.tensor(0.0, device=device)

        loss = alpha * attr_loss + (1.0 - alpha) * struct_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def compute_anomaly_scores(
    model: DominantModel,
    data,
    alpha: float,
    n_neg_eval: int = 1_000_000,
) -> np.ndarray:
    model.eval()
    model = model.cpu()
    data  = data.cpu()
    N     = data.num_nodes
    x, edge_index = data.x, data.edge_index

    print("  → Encoding the full graph on CPU ...")
    z     = model.encode(x, edge_index)
    x_hat = model.decode_attr(z)

    attr_scores = ((x_hat - x) ** 2).mean(dim=1).numpy()
    print(f"  ✓ Attributes: min={attr_scores.min():.4f}  max={attr_scores.max():.4f}")

    E = edge_index.size(1)
    struct_sum   = np.zeros(N, dtype=np.float64)
    struct_count = np.zeros(N, dtype=np.float64)

    print(f"  → Scoring structure ({E:,} positive edges in chunks of {STRUCT_EVAL_CHUNK:,}) ...")
    for start in range(0, E, STRUCT_EVAL_CHUNK):
        ei_c    = edge_index[:, start:start + STRUCT_EVAL_CHUNK]
        scores  = model.decode_struct(z, ei_c).numpy()
        err     = -np.log(scores + 1e-8)
        np.add.at(struct_sum,   ei_c[0].numpy(), err)
        np.add.at(struct_count, ei_c[0].numpy(), 1.0)

    actual_neg = min(n_neg_eval, E)
    print(f"  → Scoring structure ({actual_neg:,} negative edges) ...")
    neg_ei = torch.randint(0, N, (2, actual_neg))
    for start in range(0, actual_neg, STRUCT_EVAL_CHUNK):
        chunk  = neg_ei[:, start:start + STRUCT_EVAL_CHUNK]
        scores = model.decode_struct(z, chunk).numpy()
        err    = -np.log(1.0 - scores + 1e-8)
        np.add.at(struct_sum,   chunk[0].numpy(), err)
        np.add.at(struct_count, chunk[0].numpy(), 1.0)

    struct_scores = struct_sum / np.maximum(struct_count, 1.0)
    print(f"  ✓ Structure : min={struct_scores.min():.4f}  max={struct_scores.max():.4f}")

    raw    = alpha * attr_scores + (1.0 - alpha) * struct_scores
    mn, mx = raw.min(), raw.max()
    return ((raw - mn) / (mx - mn + 1e-8)).astype(np.float32)


def save_results(
    fold_metrics: list[dict],
    fold_infos: list[dict],
    params: dict,
    out_dir: Path,
    n_folds: int,
) -> None:
    _skip = {"proba", "labels"}
    agg   = aggregate_fold_metrics(fold_metrics) if len(fold_metrics) > 1 else None

    output = {
        "model":           "DOMINANT",
        "generated":       datetime.now().strftime("%Y-%m-%d %H:%M"),
        "cv_folds":        n_folds,
        "hyperparameters": params,
        "folds": [
            {
                "fold":        fi["fold"],
                "n_train":     fi["n_train"],
                "n_test":      fi["n_test"],
                "train_until": fi["t_train_end"],
                "test_until":  fi["t_test_end"],
                "metrics":     {k: round(v, 6) for k, v in m.items() if k not in _skip and isinstance(v, float)},
            }
            for m, fi in zip(fold_metrics, fold_infos)
        ],
    }
    if agg:
        output["aggregated"] = {k: round(v, 6) for k, v in agg.items() if isinstance(v, float)}

    out_path = out_dir / "results_dominant.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"✓ Results saved to {out_path}")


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


def parse_args():
    p = argparse.ArgumentParser(
        description="DOMINANT anomaly detection with a GCN autoencoder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
  uv run python -m epidemic_contact.legacy.anomaly.dominant --config configs/anomaly/peak_2020_base.yaml
  uv run python -m epidemic_contact.legacy.anomaly.dominant --run peak_2020_base
  uv run python -m epidemic_contact.legacy.anomaly.dominant --run peak_2020_base --epochs 30 --alpha 0.7
""",
    )
    p.add_argument("--config",       type=str,   default=None, metavar="YAML",
                   help="YAML configuration file (configs/anomaly/*.yaml)")
    p.add_argument("--run",          type=str,   default=None, metavar="EXPERIMENT",
                   help="GNN experiment under output/runs/gnn/ (default: latest)")
    p.add_argument("--hidden-dim",   type=int,   default=64)
    p.add_argument("--n-layers",     type=int,   default=2)
    p.add_argument("--dropout",      type=float, default=0.0)
    p.add_argument("--alpha",        type=float, default=0.5)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--epochs",       type=int,   default=30)
    p.add_argument("--batch-size",   type=int,   default=2048)
    p.add_argument("--train-ratio",  type=float, default=0.7)
    p.add_argument("--cv-folds",     type=int,   default=4,
                   help="Number of temporal folds (1 for a single split, default: 4)")
    p.add_argument("--features",     type=str,   default="manual", choices=["manual", "all"])
    p.add_argument("--n-neg-eval",   type=int,   default=1_000_000)
    p.add_argument("--cpu",          action="store_true")
    p.add_argument("--no-plot",      action="store_true")

    pre, _ = p.parse_known_args()
    if pre.config:
        apply_yaml_defaults(p, pre.config)

    return p.parse_args()


def main():
    args    = parse_args()
    run_dir = get_run_dir(args.run or getattr(args, "gnn_run", None))

    graph_path = run_dir / "graph_pyg.pt"
    if not graph_path.exists():
        raise FileNotFoundError(
            f"Graph not found at {graph_path}\n"
            f"First run:\n"
            f"  uv run python -m epidemic_contact.legacy.gnn.build_graph --config configs/gnn/peak_2020_base.yaml"
        )

    out_dir = run_dir / "anomaly"
    out_dir.mkdir(exist_ok=True)

    print(f"\n{'='*60}")
    print(f"DOMINANT — {run_dir.name}")
    print(f"Results → {out_dir}")
    print(f"{'='*60}")

    data = torch.load(graph_path, weights_only=False)
    print(f"✓ Loaded graph with {data.num_nodes:,} nodes and {data.edge_index.shape[1]:,} edges")
    print(f"  Features: {data.x.shape[1]}  |  Positive labels: {data.y.sum().item():,}")

    if args.features == "manual":
        data.x   = data.x[:, -N_MANUAL_FEATURES:]
        feat_desc = f"handcrafted (last {N_MANUAL_FEATURES} of {data.x.shape[1] + N_MANUAL_FEATURES} columns)"
    else:
        feat_desc = f"all ({data.x.shape[1]} dimensions)"
    in_channels = data.x.shape[1]
    print(f"  Features : {feat_desc}  →  in_channels={in_channels}")

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"  Device : {device}")

    params = {
        "hidden_dim":  args.hidden_dim,
        "n_layers":    args.n_layers,
        "dropout":     args.dropout,
        "alpha":       args.alpha,
        "lr":          args.lr,
        "epochs":      args.epochs,
        "batch_size":  args.batch_size,
        "train_ratio": args.train_ratio,
        "cv_folds":    args.cv_folds,
        "features":    feat_desc,
        "device":      str(device),
    }

    splits = sliding_window_splits(
        data.first_contact_time, data.num_nodes, args.cv_folds, args.train_ratio,
    )
    print(f"\n  Sliding window CV : {len(splits)} fold(s)")

    fold_metrics: list[dict] = []
    fold_infos:   list[dict] = []
    last_scores_test: np.ndarray | None = None
    last_y_test:      np.ndarray | None = None
    last_fi:          dict | None       = None
    last_model_state: dict | None       = None

    for train_mask, test_mask, fold_info in splits:
        fi = fold_info
        n_infected_test = int(data.y[test_mask].sum())
        print(f"\n{'='*60}")
        print(f"Fold {fi['fold']+1}/{fi['n_folds']}  —  "
              f"Train through {fi['t_train_end']}  |  Test through {fi['t_test_end']}")
        print(f"  Train: {fi['n_train']:,} nodes  |  Test: {fi['n_test']:,} nodes  "
              f"({n_infected_test:,} positives)")

        if n_infected_test == 0:
            print("  ⚠  No positives in the test set. Skipping this fold.")
            continue

        model = DominantModel(
            in_channels=in_channels,
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
            dropout=args.dropout,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        loader = NeighborLoader(
            data,
            num_neighbors=[15, 10],
            batch_size=args.batch_size,
            input_nodes=train_mask,
            shuffle=True,
        )

        print(f"\n→ Training for {args.epochs} epochs with alpha={args.alpha} ...")
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, loader, optimizer, args.alpha, device)
            if epoch == 1 or epoch % 5 == 0:
                print(f"  Epoch {epoch:3d}/{args.epochs}  loss={loss:.6f}")

        print("\n→ Computing anomaly scores on CPU (full batch) ...")
        all_scores   = compute_anomaly_scores(model, data, args.alpha, args.n_neg_eval)
        scores_test  = all_scores[test_mask.numpy()]
        y_test       = data.y[test_mask].numpy().astype(np.int32)

        metrics = compute_metrics(scores_test, y_test)
        print("\n  DOMINANT results:")
        print_metrics(metrics)

        fold_metrics.append(metrics)
        fold_infos.append(fi)
        last_scores_test = scores_test
        last_y_test      = y_test
        last_fi          = fi
        last_model_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}

    if not fold_metrics:
        raise RuntimeError("No usable folds.")

    if args.cv_folds > 1:
        agg = aggregate_fold_metrics(fold_metrics)
        print_cv_summary(agg, len(fold_metrics))

    save_results(fold_metrics, fold_infos, params, out_dir, args.cv_folds)

    if last_model_state is not None:
        torch.save(last_model_state, out_dir / "dominant_model.pt")
        print(f"✓ Saved the final fold model to {out_dir / 'dominant_model.pt'}")

    if not args.no_plot and last_scores_test is not None and last_fi is not None:
        feat_suffix = "manual" if args.features == "manual" else "all"
        t_split_str = f"{last_fi['t_train_end']} (fold {last_fi['fold']})"
        save_all_plots(
            proba=last_scores_test,
            labels=last_y_test,
            metrics=fold_metrics[-1],
            method_name=f"DOMINANT (features={feat_suffix}, α={args.alpha})",
            t_split_str=t_split_str,
            run_dir=out_dir,
            suffix=f"_dominant_{feat_suffix}",
        )

    print(f"\n{'='*60}")
    print(f"✓ Done — {out_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
