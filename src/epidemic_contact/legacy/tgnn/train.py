# Train the temporal GCN and GRU model.

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from epidemic_contact.config import RUNS_DIR
from epidemic_contact.config_loader import apply_yaml_defaults
from epidemic_contact.legacy.tgnn.model import TemporalGCN

TGNN_DIR = RUNS_DIR / "tgnn"


def get_run_dir(run_name: str | None) -> Path:
    if run_name:
        run_dir = TGNN_DIR / run_name
        if not run_dir.exists():
            raise FileNotFoundError(
                f"Run '{run_name}' not found in {TGNN_DIR}.\n"
                f"First run: uv run python -m epidemic_contact.legacy.tgnn.build_snapshots "
                f"--config configs/tgnn/2020_apr5_jun5.yaml"
            )
        return run_dir
    if not TGNN_DIR.exists() or not any(TGNN_DIR.iterdir()):
        raise FileNotFoundError(f"No runs found in {TGNN_DIR}.")
    return sorted(TGNN_DIR.iterdir(), key=lambda d: d.stat().st_mtime)[-1]


def train_snapshot(
    model: TemporalGCN,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    snapshot: dict,
    h: torch.Tensor,
    neg_sample_ratio: float,
) -> tuple[float, torch.Tensor]:
    model.train()
    optimizer.zero_grad()

    x           = snapshot["x"].to(h.device)
    edge_index  = snapshot["edge_index"].to(h.device)
    edge_weight = snapshot["edge_weight"].to(h.device)
    y           = snapshot["y"].to(h.device)

    out, h_next = model(x, edge_index, edge_weight, h)
    out         = out.squeeze()

    pos_idx = torch.where(y == 1)[0]
    neg_idx = torch.where(y == 0)[0]

    num_pos = len(pos_idx)
    if num_pos > 0:
        num_neg_sample = min(int(num_pos * neg_sample_ratio), len(neg_idx))
        perm           = torch.randperm(len(neg_idx))
        neg_sample_idx = neg_idx[perm[:num_neg_sample]]
        train_idx      = torch.cat([pos_idx, neg_sample_idx])
        loss           = criterion(out[train_idx], y[train_idx])
    else:
        perm           = torch.randperm(len(neg_idx))
        neg_sample_idx = neg_idx[perm[:1000]]
        loss           = criterion(out[neg_sample_idx], y[neg_sample_idx])

    loss.backward(retain_graph=True)
    optimizer.step()

    return loss.item(), h_next.detach()


def evaluate_snapshot(
    model: TemporalGCN,
    snapshot: dict,
    h: torch.Tensor,
) -> tuple[float, float, float, torch.Tensor]:
    model.eval()
    with torch.no_grad():
        x           = snapshot["x"].to(h.device)
        edge_index  = snapshot["edge_index"].to(h.device)
        edge_weight = snapshot["edge_weight"].to(h.device)
        y           = snapshot["y"].to(h.device)

        out, h_next = model(x, edge_index, edge_weight, h)
        probs       = torch.sigmoid(out.squeeze())

        pos_idx = torch.where(y == 1)[0]
        neg_idx = torch.where(y == 0)[0]

        if len(pos_idx) > 0:
            pos_preds = probs[pos_idx] > 0.5
            neg_preds = probs[neg_idx] > 0.5
            tp        = pos_preds.sum().item()
            fp        = neg_preds.sum().item()
            fn        = len(pos_idx) - tp
            recall    = tp / (tp + fn)    if (tp + fn) > 0 else 0.0
            precision = tp / (tp + fp)    if (tp + fp) > 0 else 0.0
            f1        = (2 * precision * recall / (precision + recall)
                         if (precision + recall) > 0 else 0.0)
        else:
            recall, precision, f1 = 0.0, 0.0, 0.0

    return recall, precision, f1, h_next


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train the temporal GCN (GCN + GRU)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
  uv run python -m epidemic_contact.legacy.tgnn.train --config configs/tgnn/2020_apr5_jun5.yaml
  uv run python -m epidemic_contact.legacy.tgnn.train --run 2020_apr5_jun5
""",
    )
    p.add_argument("--config",            type=str,   default=None, metavar="YAML")
    p.add_argument("--run",               type=str,   default=None, metavar="EXPERIMENT")
    p.add_argument("--hidden-dim",        type=int,   default=32)
    p.add_argument("--epochs",            type=int,   default=20)
    p.add_argument("--lr",                type=float, default=0.01)
    p.add_argument("--train-ratio",       type=float, default=0.7)
    p.add_argument("--neg-sample-ratio",  type=float, default=20.0,
                   help="Negatives per positive in each snapshot (default: 20)")
    p.add_argument("--cpu",              action="store_true")

    pre, _ = p.parse_known_args()
    if pre.config:
        apply_yaml_defaults(p, pre.config)
    return p.parse_args()


def main() -> None:
    args    = parse_args()
    run_dir = get_run_dir(args.run or getattr(args, "experiment", None))

    print(f"\n{'='*60}")
    print(f"Temporal GCN training — {run_dir.name}")
    print(f"{'='*60}")

    data      = torch.load(run_dir / "snapshots.pt", weights_only=False)
    snapshots = data["snapshots"]
    num_nodes = data["num_nodes"]
    print(f"✓ Loaded {len(snapshots)} snapshots  |  {num_nodes:,} nodes")

    for snap in snapshots:
        snap["x"][:, 0] = torch.log1p(snap["x"][:, 0])
        snap["x"][:, 1] = torch.log1p(snap["x"][:, 1])
        snap["edge_weight"] = torch.log1p(snap["edge_weight"])

    n_train     = max(1, int(len(snapshots) * args.train_ratio))
    train_snaps = snapshots[:n_train]
    test_snaps  = snapshots[n_train:]
    if not test_snaps:
        test_snaps = snapshots[-2:]
    print(f"  Train : {len(train_snaps)} snapshots  |  Test : {len(test_snaps)} snapshots")

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"  Device : {device}")

    model     = TemporalGCN(in_channels=2, hidden_channels=args.hidden_dim).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"\n  hidden_dim={args.hidden_dim}  lr={args.lr}  epochs={args.epochs}  "
          f"neg_sample_ratio={args.neg_sample_ratio}")
    print(f"\n{'─'*60}")
    print(f"{'Epoch':>6}  {'Loss':>10}  {'Recall':>10}  {'F1':>10}")
    print(f"{'─'*60}")

    history = []

    for epoch in range(1, args.epochs + 1):
        h           = torch.zeros(num_nodes, args.hidden_dim, device=device)
        epoch_losses = []

        for snap in train_snaps:
            loss, h = train_snapshot(model, optimizer, criterion, snap, h,
                                     args.neg_sample_ratio)
            epoch_losses.append(loss)

        avg_loss = sum(epoch_losses) / len(epoch_losses)

        h_test  = h.detach()
        recalls, precs, f1s = [], [], []
        for snap in test_snaps:
            rec, prec, f1, h_test = evaluate_snapshot(model, snap, h_test)
            recalls.append(rec)
            precs.append(prec)
            f1s.append(f1)

        avg_rec = sum(recalls) / len(recalls)
        avg_f1  = sum(f1s)     / len(f1s)

        print(f"{epoch:>6}  {avg_loss:>10.4f}  {avg_rec:>10.4f}  {avg_f1:>10.4f}")
        history.append({"epoch": epoch, "loss": avg_loss, "recall": avg_rec, "f1": avg_f1})

    model_path = run_dir / "tgnn_model.pt"
    torch.save(model.state_dict(), model_path)
    print(f"\n✓ Saved model to {model_path}")

    results = {
        "model":      "TemporalGCN",
        "generated":  datetime.now().strftime("%Y-%m-%d %H:%M"),
        "hyperparameters": {
            "hidden_dim":       args.hidden_dim,
            "epochs":           args.epochs,
            "lr":               args.lr,
            "train_ratio":      args.train_ratio,
            "neg_sample_ratio": args.neg_sample_ratio,
        },
        "history": history,
        "final": history[-1] if history else {},
    }
    results_path = run_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2))
    print(f"✓ Saved results to {results_path}")


if __name__ == "__main__":
    main()
