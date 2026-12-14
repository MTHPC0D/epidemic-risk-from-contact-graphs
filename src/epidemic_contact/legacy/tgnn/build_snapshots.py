# Build temporal snapshots for the temporal GCN.

import argparse
from datetime import timedelta

import numpy as np
import pandas as pd
import torch

from epidemic_contact.config import INFECTION_FILE, RUNS_DIR, contact_files
from epidemic_contact.config_loader import apply_yaml_defaults, load_yaml, save_run_config

TGNN_DIR = RUNS_DIR / "tgnn"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build temporal snapshots for the temporal GCN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
  uv run python -m epidemic_contact.legacy.tgnn.build_snapshots --config configs/tgnn/2020_apr5_jun5.yaml
""",
    )
    p.add_argument("--config",               type=str, default=None, metavar="YAML")
    p.add_argument("--experiment",           type=str, default=None, metavar="NAME")
    p.add_argument("--date-start",           type=str, default=None, metavar="YYYY-MM-DD")
    p.add_argument("--date-end",             type=str, default=None, metavar="YYYY-MM-DD")
    p.add_argument("--window-days",          type=int, default=7,
                   help="Snapshot length in days (default: 7)")
    p.add_argument("--prediction-horizon",   type=int, default=14,
                   help="Prediction horizon after each snapshot in days (default: 14)")

    pre, _ = p.parse_known_args()
    if pre.config:
        apply_yaml_defaults(p, pre.config)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.experiment:
        raise ValueError("Provide --experiment directly or via --config.")
    if not args.date_start or not args.date_end:
        raise ValueError("Provide --date-start and --date-end directly or via --config.")

    cfg     = load_yaml(args.config) if args.config else {}
    run_dir = TGNN_DIR / args.experiment
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Building temporal GNN snapshots — {args.experiment}")
    print(f"  Period:      {args.date_start} → {args.date_end}")
    print(f"  window_days: {args.window_days}d  |  prediction_horizon: {args.prediction_horizon}d")
    print(f"{'='*60}\n")

    print("1. Loading diagnoses...")
    infections_df = pd.read_csv(INFECTION_FILE, usecols=["anonymous_id", "date"])
    infections_df["date"] = pd.to_datetime(infections_df["date"], utc=True, errors="coerce")
    infections_df = infections_df.dropna(subset=["date"])
    infections_dict = dict(zip(
        infections_df["anonymous_id"].astype(str),
        infections_df["date"].astype("int64") // 10**9,
    ))
    print(f"  {len(infections_dict):,} recorded diagnoses")

    active_nodes = set(infections_dict.keys())

    print("\n2. Loading contacts...")
    cols  = ["o_s", "contact_duration_sec", "src_device_id", "dst_device_id"]
    dfs   = []
    for f in contact_files():
        print(f"  → {f.name}...", flush=True)
        chunk = pd.read_csv(
            f, usecols=cols,
            dtype={"contact_duration_sec": "float32", "src_device_id": "str", "dst_device_id": "str"},
        )
        chunk = chunk[chunk["contact_duration_sec"] > 0]
        months = chunk["o_s"].str[:7]
        start_month = args.date_start[:7]
        end_month   = args.date_end[:7]
        valid_chunk = chunk[months.between(start_month, end_month)].copy()
        if len(valid_chunk) > 0:
            valid_chunk["ts"] = (
                pd.to_datetime(valid_chunk["o_s"], utc=True, format="ISO8601", errors="coerce")
                .astype("int64") // 10**9
            )
            valid_chunk = valid_chunk.dropna(subset=["ts"])
            start_ts = pd.Timestamp(args.date_start, tz="UTC").timestamp()
            end_ts   = pd.Timestamp(args.date_end,   tz="UTC").timestamp()
            valid_chunk = valid_chunk[(valid_chunk["ts"] >= start_ts) & (valid_chunk["ts"] <= end_ts)]
            dfs.append(valid_chunk)
            active_nodes.update(valid_chunk["src_device_id"].unique())
            active_nodes.update(valid_chunk["dst_device_id"].unique())

    df_contacts = pd.concat(dfs, ignore_index=True)
    del dfs
    print(f"  Kept {len(df_contacts):,} contacts")

    print(f"\n3. Encoding {len(active_nodes):,} unique nodes...")
    node_list = sorted(active_nodes)
    node2id   = {n: i for i, n in enumerate(node_list)}
    num_nodes = len(node_list)

    df_contacts["src"] = df_contacts["src_device_id"].map(node2id)
    df_contacts["dst"] = df_contacts["dst_device_id"].map(node2id)
    infections_mapped  = {node2id[n]: ts for n, ts in infections_dict.items() if n in node2id}

    print(f"\n4. Building {args.window_days}-day snapshots...")
    snapshots    = []
    current_start = pd.Timestamp(args.date_start, tz="UTC")
    end_date      = pd.Timestamp(args.date_end,   tz="UTC")
    seq_idx       = 0

    while current_start + timedelta(days=args.window_days) <= end_date:
        current_end   = current_start + timedelta(days=args.window_days)
        seq_start_ts  = current_start.timestamp()
        seq_end_ts    = current_end.timestamp()

        print(f"  Snapshot {seq_idx} : {current_start.date()} → {current_end.date()}", flush=True)

        mask            = (df_contacts["ts"] >= seq_start_ts) & (df_contacts["ts"] < seq_end_ts)
        window_contacts = df_contacts[mask]

        srcs      = window_contacts["src"].values.astype(np.int64)
        dsts      = window_contacts["dst"].values.astype(np.int64)
        durations = window_contacts["contact_duration_sec"].values.astype(np.float32)

        X          = np.zeros((num_nodes, 2), dtype=np.float32)
        X[:, 0]    = np.bincount(srcs, minlength=num_nodes) + np.bincount(dsts, minlength=num_nodes)
        X[:, 1]    = (
            np.bincount(srcs, weights=durations, minlength=num_nodes)
            + np.bincount(dsts, weights=durations, minlength=num_nodes)
        )

        edge_index  = np.vstack([np.concatenate([srcs, dsts]), np.concatenate([dsts, srcs])])
        edge_weight = np.concatenate([durations, durations])

        pred_start_ts = seq_end_ts
        pred_end_ts   = seq_end_ts + args.prediction_horizon * 86400
        Y             = np.zeros(num_nodes, dtype=np.float32)
        n_pos         = 0
        for n_id, inf_ts in infections_mapped.items():
            if pred_start_ts <= inf_ts < pred_end_ts:
                Y[n_id] = 1.0
                n_pos  += 1

        print(f"    Edges: {edge_index.shape[1] // 2:,}  |  Positives: {n_pos:,}")

        snapshots.append({
            "x":           torch.tensor(X,           dtype=torch.float),
            "edge_index":  torch.tensor(edge_index,  dtype=torch.long),
            "edge_weight": torch.tensor(edge_weight, dtype=torch.float),
            "y":           torch.tensor(Y,           dtype=torch.float),
            "seq_start":   seq_start_ts,
            "seq_end":     seq_end_ts,
        })

        current_start += timedelta(days=args.window_days)
        seq_idx       += 1

    out_path = run_dir / "snapshots.pt"
    torch.save({"snapshots": snapshots, "num_nodes": num_nodes, "node2id": node2id}, out_path)
    save_run_config(cfg, run_dir)

    print(f"\n✓ Saved {seq_idx} snapshots to {out_path}")
    print(f"  num_nodes={num_nodes:,}  |  "
          f"→ uv run python -m epidemic_contact.legacy.tgnn.train --run {args.experiment}")


if __name__ == "__main__":
    main()
