# Train a GNN on the time-decayed line graph with a temporal split.

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import NeighborLoader

from epidemic_contact.config import OUTPUT_DIR
from epidemic_contact.legacy.metrics.evaluate import (
    compute_metrics,
    compute_pos_weight,
    print_metrics,
    temporal_split,
)
from epidemic_contact.legacy.metrics.plots import save_all_plots
from epidemic_contact.legacy.tdlg.model import TDLGNet

RUNS_DIR = OUTPUT_DIR / "runs"


def get_run_dir(run_name: str | None) -> Path:
    if not RUNS_DIR.is_dir():
        raise FileNotFoundError(f"No runs found in {RUNS_DIR}.")
    if run_name:
        run_dir = RUNS_DIR / run_name
        if not run_dir.exists():
            raise FileNotFoundError(
                f"Run '{run_name}' not found in {RUNS_DIR}.\n"
                f"Available runs: {[d.name for d in RUNS_DIR.iterdir() if d.is_dir()]}"
            )
        return run_dir
    all_runs = [d for d in RUNS_DIR.iterdir() if d.is_dir()]
    if not all_runs:
        raise FileNotFoundError("No runs found in output/runs/.")
    tdlg_runs = [d for d in all_runs if "_tdlg_gnn" in d.name]
    candidates = tdlg_runs if tdlg_runs else all_runs
    return sorted(candidates, key=lambda d: d.stat().st_mtime)[-1]


def train_epoch(
    model: TDLGNet,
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
        logits = model(batch.x, batch.edge_index)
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
    model: TDLGNet,
    data,
    mask: torch.Tensor,
) -> dict:
    model.eval()
    cpu_model = model.cpu()
    data_cpu  = data.cpu()

    logits = cpu_model(data_cpu.x, data_cpu.edge_index)
    proba  = torch.sigmoid(logits[mask]).numpy()
    labels = data_cpu.y[mask].numpy()

    return compute_metrics(proba, labels)


def save_training_params(
    args,
    data,
    train_mask: torch.Tensor,
    test_mask: torch.Tensor,
    t_split_str: str,
    final: dict,
    run_dir: Path,
) -> None:
    n_train_pos = int(data.y[train_mask].sum().item())
    n_test_pos  = int(data.y[test_mask].sum().item())

    lines = [
        "Training Parameters — TDLGNet",
        "=" * 45,
        f"Run date:          {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "TDLG data:",
        f"  Nodes (contacts): {data.num_nodes:,}",
        f"  Temporal edges: {data.edge_index.shape[1]:,}",
        f"  Node features:    {data.x.shape[1]}",
        f"  Positive contacts: {int(data.y.sum().item()):,} "
        f"({100 * data.y.float().mean().item():.2f}%)",
        "",
        "Temporal split:",
        f"  Cutoff:          {t_split_str}",
        f"  Train            : {train_mask.sum().item():,} contacts  "
        f"({n_train_pos:,} positives, {100*n_train_pos/max(train_mask.sum().item(),1):.2f}%)",
        f"  Test             : {test_mask.sum().item():,} contacts  "
        f"({n_test_pos:,} positives, {100*n_test_pos/max(test_mask.sum().item(),1):.2f}%)",
        "",
        "Hyperparameters:",
        f"  hidden_dim       : {args.hidden_dim}",
        f"  n_layers         : {args.n_layers}",
        f"  conv_type        : {args.conv_type}",
        f"  dropout          : {args.dropout}",
        f"  lr               : {args.lr}",
        f"  epochs           : {args.epochs}",
        f"  batch_size       : {args.batch_size}",
        f"  train_ratio      : {args.train_ratio}",
        "",
        "Results:",
        f"  ROC AUC          : {final['auc']:.4f}",
        f"  Avg Precision    : {final['ap']:.4f}",
        f"  F1 (best threshold): {final.get('f1', float('nan')):.4f}  "
        f"[threshold = {final.get('threshold', float('nan')):.3f}]",
        f"  Precision        : {final.get('precision', float('nan')):.4f}",
        f"  Recall           : {final.get('recall', float('nan')):.4f}",
        f"  MCC              : {final.get('mcc', float('nan')):.4f}",
        f"  Accuracy         : {final.get('accuracy', float('nan')):.4f}  "
        f"(⚠ unreliable with severe class imbalance)",
        f"  Precision@1%     : {final.get('prec_at_k', float('nan')):.4f}  "
        f"(top {final.get('k', '?')} contacts)",
        f"  Recall@1%        : {final.get('rec_at_k', float('nan')):.4f}  "
        f"(top {final.get('k', '?')} contacts)",
    ]
    out = run_dir / "training_params.txt"
    out.write_text("\n".join(lines))
    print(f"✓ Saved parameters to {out}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Train a GNN on the TDLG with a temporal split",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
  uv run python -m epidemic_contact.legacy.tdlg.train --run 2020-04-05_2020-04-20_tdlg_gnn
  uv run python -m epidemic_contact.legacy.tdlg.train --run 2020-04-05_2020-04-20_tdlg_gnn --epochs 100 --hidden-dim 64
""",
    )
    p.add_argument("--run",         type=str,   default=None,
                   help="Run name (default: latest TDLG run)")
    p.add_argument("--hidden-dim",  type=int,   default=32,
                   help="GNN hidden dimension (default: 32)")
    p.add_argument("--n-layers",    type=int,   default=1,
                   help="Number of convolution layers (default: 1)")
    p.add_argument("--conv-type",   type=str,   default="gcn", choices=["gcn", "sage"],
                   help="Convolution type (default: gcn)")
    p.add_argument("--dropout",     type=float, default=0.1,
                   help="Dropout rate (default: 0.1)")
    p.add_argument("--lr",          type=float, default=1e-3,
                   help="Learning rate (default: 1e-3)")
    p.add_argument("--epochs",      type=int,   default=50,
                   help="Epoch count (default: 50)")
    p.add_argument("--batch-size",  type=int,   default=4096,
                   help="NeighborLoader batch size (default: 4096)")
    p.add_argument("--train-ratio", type=float, default=0.7,
                   help="Temporal training fraction (default: 0.7)")
    p.add_argument("--no-plot",     action="store_true",
                   help="Skip plots")
    return p.parse_args()


def main():
    args = parse_args()

    run_dir    = get_run_dir(args.run)
    graph_path = run_dir / "tdlg_gnn_graph.pt"

    if not graph_path.exists():
        raise FileNotFoundError(
            f"TDLG graph missing: {graph_path}\n"
            f"First run:\n"
            f"  uv run python -m epidemic_contact.legacy.tdlg.build --date-start ... --date-end ..."
        )

    print(f"\n{'='*60}")
    print(f"Training TDLGNet — {run_dir.name}")
    print(f"{'='*60}")

    data = torch.load(graph_path, weights_only=False)
    print(f"✓ Loaded TDLG graph with {data.num_nodes:,} nodes, "
          f"{data.edge_index.shape[1]:,} edges")
    print(f"  Node features: {data.x.shape[1]}  |  "
          f"Positive contacts: {data.y.sum().item():,}")

    train_mask, test_mask, t_split_str = temporal_split(
        data.contact_time, data.num_nodes, args.train_ratio,
    )
    print(f"\n  Split at {t_split_str}")
    print(f"  Train : {train_mask.sum().item():,} contacts  "
          f"({data.y[train_mask].sum().item():,} positives)")
    print(f"  Test  : {test_mask.sum().item():,} contacts  "
          f"({data.y[test_mask].sum().item():,} positives)")

    if data.y[test_mask].sum().item() == 0:
        raise ValueError(
            "⚠  No positive contacts in the test set.\n"
            "   Extend the time window or reduce --train-ratio."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device : {device}")

    model = TDLGNet(
        in_channels=data.x.shape[1],
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        conv_type=args.conv_type,
        dropout=args.dropout,
    ).to(device)
    print(f"  Model: {model}")

    pos_weight = compute_pos_weight(data.y[train_mask]).to(device)
    criterion  = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer  = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"  pos_weight = {pos_weight.item():.1f}")

    train_loader = NeighborLoader(
        data,
        num_neighbors=[15, 10],
        batch_size=args.batch_size,
        input_nodes=train_mask,
        shuffle=True,
    )

    print(f"\n{'─'*60}")
    print(f"{'Epoch':>6}  {'Train Loss':>12}  {'Test AUC':>10}  {'Test AP':>10}")
    print(f"{'─'*60}")

    best_auc   = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model = model.to(device)
        loss  = train_epoch(model, train_loader, optimizer, criterion, device)

        if epoch % 5 == 0 or epoch == 1:
            metrics = evaluate(model, data, test_mask)
            auc = metrics["auc"]
            ap  = metrics["ap"]
            marker = " ★" if (not np.isnan(auc) and auc > best_auc) else ""
            print(f"{epoch:>6}  {loss:>12.4f}  {auc:>10.4f}  {ap:>10.4f}{marker}")
            if not np.isnan(auc) and auc > best_auc:
                best_auc   = auc
                best_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}
            model = model.to(device)
        else:
            print(f"{epoch:>6}  {loss:>12.4f}")

    print(f"\n→ Best test AUC: {best_auc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    final = evaluate(model, data, test_mask)
    print(f"\n{'='*50}")
    print_metrics(final)
    print(f"{'='*50}")

    if not args.no_plot and "proba" in final:
        save_all_plots(
            final["proba"], final["labels"],
            final, "TDLGNet", t_split_str, run_dir,
        )

    save_training_params(args, data, train_mask, test_mask, t_split_str, final, run_dir)

    model_path = run_dir / "tdlg_gnn_model.pt"
    torch.save(model.cpu().state_dict(), model_path)
    print(f"✓ Saved model to {model_path}")


if __name__ == "__main__":
    main()
