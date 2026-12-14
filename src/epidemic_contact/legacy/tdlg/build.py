# Build the time-decayed line graph (TDLG) for GNN training.

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from epidemic_contact.config import OUTPUT_DIR
from epidemic_contact.data.contacts import encode_nodes, load_all_contacts, sigmoid_weights
from epidemic_contact.data.infections import load_infections

RUNS_DIR = OUTPUT_DIR / "runs"


def build_tdlg_edges(
    edges: np.ndarray,
    times: np.ndarray,
    max_window: float,
) -> tuple[np.ndarray, np.ndarray]:
    person_contacts = defaultdict(list)
    for i, (src, dst) in enumerate(edges):
        person_contacts[src].append(i)
        person_contacts[dst].append(i)

    src_list = []
    dst_list = []
    weights  = []

    for person, contact_ids in person_contacts.items():
        if len(contact_ids) < 2:
            continue
        contact_ids_sorted = sorted(contact_ids, key=lambda i: times[i])

        for j in range(len(contact_ids_sorted) - 1):
            c_i   = contact_ids_sorted[j]
            c_ip1 = contact_ids_sorted[j + 1]
            dt    = times[c_ip1] - times[c_i]

            if dt > max_window:
                continue

            src_list.append(c_i)
            dst_list.append(c_ip1)
            weights.append(np.exp(-dt / max_window))

    edge_index = np.array([src_list, dst_list], dtype=np.int64)
    edge_attr  = np.array(weights, dtype=np.float32)

    print(f"✓ Line graph: {edge_index.shape[1]:,} temporal edges "
          f"(across {len(person_contacts):,} users)")

    return edge_index, edge_attr


def build_causal_labels(
    edges: np.ndarray,
    times: np.ndarray,
    id_to_idx: dict,
    infected_dict: dict,
) -> np.ndarray:
    idx_to_id = {v: k for k, v in id_to_idx.items()}
    labels = np.zeros(len(times), dtype=np.float32)

    for i, (src_idx, dst_idx) in enumerate(edges):
        t_contact = times[i]
        src_id = idx_to_id.get(src_idx)
        dst_id = idx_to_id.get(dst_idx)

        src_diag = infected_dict.get(src_id)
        dst_diag = infected_dict.get(dst_id)

        if (src_diag is not None and src_diag > t_contact) or \
           (dst_diag is not None and dst_diag > t_contact):
            labels[i] = 1.0

    n_pos = int(labels.sum())
    print(f"✓ Time-based labels: {n_pos:,} positive contacts / {len(labels):,} "
          f"({100 * n_pos / len(labels):.2f}%)")

    return labels


def build_node_features(
    durations: np.ndarray,
    times: np.ndarray,
    sigmoid_threshold: float,
    sigmoid_scale: float,
) -> np.ndarray:
    w = sigmoid_weights(durations, sigmoid_threshold, sigmoid_scale)

    t_min, t_max = times.min(), times.max()
    t_range = t_max - t_min if t_max > t_min else 1.0
    time_norm = ((times - t_min) / t_range).astype(np.float32)

    d_max = durations.max() if durations.max() > 0 else 1.0
    duration_norm = (durations / d_max).astype(np.float32)

    features = np.column_stack([w, time_norm, duration_norm])
    print(f"✓ Node features: {features.shape} (sigmoid_weight, time_norm, duration_norm)")

    return features


def save_summary(
    run_dir: Path,
    n_contacts: int,
    n_edges: int,
    n_persons: int,
    n_pos: int,
    args,
) -> None:
    lines = [
        "Time-decayed line graph (TDLG) summary",
        "=" * 50,
        f"  Window:            {args.date_start} → {args.date_end}",
        f"  Nodes (contacts):  {n_contacts:,}",
        f"  Temporal edges:    {n_edges:,}",
        f"  Unique users:      {n_persons:,}",
        f"  Positive contacts: {n_pos:,} ({100 * n_pos / n_contacts:.2f}%)",
        f"  max_window:        {args.max_window / 86400:.0f} days",
        f"  sigmoid_threshold : {args.sigmoid_threshold}",
        f"  sigmoid_scale     : {args.sigmoid_scale}",
    ]
    out = run_dir / "tdlg_gnn_summary.txt"
    out.write_text("\n".join(lines))
    print(f"✓ Saved summary to {out}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Build the time-decayed line graph (TDLG)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
  uv run python -m epidemic_contact.legacy.tdlg.build --date-start 2020-04-05 --date-end 2020-04-20
  uv run python -m epidemic_contact.legacy.tdlg.build --date-start 2020-03-01 --date-end 2020-04-30 --tag longwindow
""",
    )
    p.add_argument("--date-start", type=str, required=True)
    p.add_argument("--date-end",   type=str, required=True)
    p.add_argument("--max-window", type=float, default=14 * 86400,
                   help="Maximum time window in seconds (default: 14 days)")
    p.add_argument("--sigmoid-threshold", type=float, default=300.0,
                   help="Duration sigmoid midpoint (default: 300 s)")
    p.add_argument("--sigmoid-scale", type=float, default=100.0,
                   help="Sigmoid scale (default: 100 s)")
    p.add_argument("--tag", type=str, default=None,
                   help="Optional run name suffix")
    return p.parse_args()


def main():
    args = parse_args()

    tag = f"_{args.tag}" if args.tag else ""
    run_name = f"{args.date_start}_{args.date_end}_tdlg_gnn{tag}"
    run_dir  = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Building TDLG — {run_name}")
    print(f"{'='*60}\n")

    df = load_all_contacts(args.date_start, args.date_end)
    times     = df["o_s"].to_numpy(dtype=np.float64)
    durations = df["contact_duration_sec"].to_numpy(dtype=np.float64)

    edges, id_to_idx = encode_nodes(df)

    infected_dict = load_infections()

    print(f"\n→ Building line graph (max_window = {args.max_window / 86400:.0f} days)...")
    edge_index, edge_attr = build_tdlg_edges(edges, times, args.max_window)

    node_features = build_node_features(
        durations, times, args.sigmoid_threshold, args.sigmoid_scale,
    )

    labels = build_causal_labels(edges, times, id_to_idx, infected_dict)

    from torch_geometric.data import Data

    data = Data(
        x=torch.tensor(node_features, dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
        y=torch.tensor(labels, dtype=torch.float32),
        contact_time=torch.tensor(times, dtype=torch.float64),
    )

    print("\n→ TDLG graph:")
    print(f"  Nodes (contacts): {data.num_nodes:,}")
    print(f"  Edges:            {data.edge_index.shape[1]:,}")
    print(f"  Node features:    {data.x.shape[1]}")
    print(f"  Positive contacts: {int(data.y.sum().item()):,}")

    graph_path = run_dir / "tdlg_gnn_graph.pt"
    torch.save(data, graph_path)
    print(f"\n✓ Saved graph to {graph_path}")

    save_summary(
        run_dir, data.num_nodes, data.edge_index.shape[1],
        len(id_to_idx), int(data.y.sum().item()), args,
    )

    print(f"\n{'='*60}")
    print(f"✓ Built TDLG — {run_dir}")
    print(f"  → Run: uv run python -m epidemic_contact.legacy.tdlg.train --run {run_name}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
