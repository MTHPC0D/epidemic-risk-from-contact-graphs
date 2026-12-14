# Score exposure by proximity to known cases in the contact network.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import precision_recall_curve

from epidemic_contact.config import RUNS_DIR
from epidemic_contact.config_loader import flatten_config, load_yaml
from epidemic_contact.data.contacts import load_all_contacts, sigmoid_weights
from epidemic_contact.data.infections import load_infections
from epidemic_contact.legacy.metrics.evaluate import compute_metrics, print_metrics
from epidemic_contact.legacy.metrics.plots import save_all_plots

TDLG_EMBED_DIR = RUNS_DIR / "tdlg_embed"


def load_tdlg_run(tdlg_run: str) -> tuple[dict, dict, Path]:
    run_dir = TDLG_EMBED_DIR / tdlg_run
    pt_path = run_dir / "tdlg_embeddings.pt"
    if not pt_path.exists():
        raise FileNotFoundError(
            f"TDLG run not found at {pt_path}\n"
            f"First run:\n"
            f"  uv run python -m epidemic_contact.legacy.tdlg.embed --config configs/tdlg_embed/peak_2020_base.yaml"
        )
    payload  = torch.load(pt_path, weights_only=False)
    cfg_path = run_dir / "config.yaml"
    cfg_flat = flatten_config(load_yaml(str(cfg_path))) if cfg_path.exists() else {}
    return payload, cfg_flat, run_dir


def build_person_adjacency(
    df: pd.DataFrame,
    id_to_idx: dict,
    contact_weights: np.ndarray,
    n_persons: int,
) -> sp.csr_matrix:
    src_idx = df["src_device_id"].map(id_to_idx)
    dst_idx = df["dst_device_id"].map(id_to_idx)
    valid   = src_idx.notna() & dst_idx.notna()

    srcs = src_idx[valid].to_numpy(dtype=np.int32)
    dsts = dst_idx[valid].to_numpy(dtype=np.int32)
    w    = contact_weights[valid.to_numpy()]

    rows = np.concatenate([srcs, dsts])
    cols = np.concatenate([dsts, srcs])
    vals = np.concatenate([w,    w   ])

    adj = sp.csr_matrix(
        (vals, (rows, cols)),
        shape=(n_persons, n_persons),
        dtype=np.float32,
    )

    n_lost = int((~valid).sum())
    if n_lost > 0:
        print(f"  (skipped {n_lost:,} contacts with device IDs absent from the TDLG run)")
    print(f"✓ User adjacency: {n_persons:,} nodes, {adj.nnz:,} entries")
    return adj


def compute_exposure_scores(
    adj: sp.csr_matrix,
    infected_known_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    infected_vec  = infected_known_mask.astype(np.float32)
    exposure_raw  = np.array(adj.dot(infected_vec)).ravel()
    total_weight  = np.array(adj.sum(axis=1)).ravel()
    exposure_norm = exposure_raw / (total_weight + 1e-8)

    n_exposed = int((exposure_raw > 0).sum())
    print(f"✓ {n_exposed:,} users exposed to at least one known case "
          f"({100 * n_exposed / max(len(exposure_raw), 1):.1f}%)")
    return exposure_raw, exposure_norm


def recall_threshold_table(
    proba: np.ndarray,
    labels: np.ndarray,
    recall_targets: list[float],
) -> list[dict]:
    prec_curve, rec_curve, thresholds = precision_recall_curve(labels, proba)
    rows = []
    for target in recall_targets:
        valid = np.where(rec_curve[:-1] >= target)[0]
        if len(valid) == 0:
            rows.append({
                "recall_target": target,
                "recall": None, "precision": None,
                "threshold": None, "f1": None,
            })
            continue
        idx = int(valid[-1])
        denom = prec_curve[idx] + rec_curve[idx]
        f1 = float(2 * prec_curve[idx] * rec_curve[idx] / (denom + 1e-9))
        rows.append({
            "recall_target": target,
            "recall":     float(rec_curve[idx]),
            "precision":  float(prec_curve[idx]),
            "threshold":  float(thresholds[idx]),
            "f1":         f1,
        })
    return rows


def print_recall_table(rows: list[dict]) -> None:
    print("\n  Target recall │ Actual recall │ Precision │ Threshold │ F1")
    print(f"  {'─'*60}")
    for r in rows:
        if r["recall"] is None:
            print(f"  {r['recall_target']:.0%}           │ (unreachable)")
        else:
            print(
                f"  {r['recall_target']:.0%}         │ "
                f"{r['recall']:.4f}    │ "
                f"{r['precision']:.4f}    │ "
                f"{r['threshold']:.4f} │ "
                f"{r['f1']:.4f}"
            )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate the TDLG exposure score without a GNN (option B)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
  uv run python -m epidemic_contact.legacy.tdlg.exposure_score --tdlg-run peak_2020_base
  uv run python -m epidemic_contact.legacy.tdlg.exposure_score --tdlg-run peak_2020_base --train-ratio 0.8
  uv run python -m epidemic_contact.legacy.tdlg.exposure_score --tdlg-run peak_2020_base --no-plot
""",
    )
    p.add_argument("--tdlg-run",    required=True,  metavar="EXPERIMENT",
                   help="TDLG run name under output/runs/tdlg_embed/<EXPERIMENT>/")
    p.add_argument("--train-ratio", type=float, default=None,
                   help="Temporal training fraction (default: TDLG run setting or 0.7)")
    p.add_argument("--no-plot",     action="store_true",
                   help="Skip Matplotlib and Plotly figures")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print(f"\n{'='*60}")
    print(f"TDLG exposure score — {args.tdlg_run}")
    print(f"{'='*60}\n")

    payload, cfg_flat, run_dir = load_tdlg_run(args.tdlg_run)

    labels_binary      = payload["labels"].numpy()
    id_to_idx          = payload["id_to_idx"]
    first_contact_time = payload["first_contact_time"].numpy()
    date_start         = payload["date_start"]
    date_end           = payload["date_end"]
    n_persons          = len(id_to_idx)

    sigmoid_threshold = float(cfg_flat.get("sigmoid_threshold", 900.0))
    sigmoid_scale     = float(cfg_flat.get("sigmoid_scale",     300.0))
    min_duration      = float(cfg_flat.get("min_duration",      0.0))
    train_ratio = (
        args.train_ratio
        if args.train_ratio is not None
        else float(cfg_flat.get("train_ratio", 0.7))
    )

    print(f"  Run         : {run_dir}")
    print(f"  Period:     {date_start} → {date_end}")
    print(f"  Users:      {n_persons:,}  |  Positive labels: {int(labels_binary.sum()):,}")
    print(f"  sigmoid_threshold={sigmoid_threshold:.0f}s  "
          f"sigmoid_scale={sigmoid_scale:.0f}s  "
          f"min_duration={min_duration:.0f}s")
    print(f"  train_ratio : {train_ratio}")

    print("\n→ Loading raw contacts ...")
    df = load_all_contacts(date_start, date_end)
    if min_duration > 0:
        n_before = len(df)
        df = df[df["contact_duration_sec"] >= min_duration].reset_index(drop=True)
        print(f"  Hard cutoff ≥ {min_duration:.0f}s : {n_before:,} → {len(df):,} contacts")

    durations       = df["contact_duration_sec"].to_numpy(dtype=np.float64)
    contact_weights = sigmoid_weights(durations, sigmoid_threshold, sigmoid_scale)

    print("\n→ Building the user adjacency matrix ...")
    adj = build_person_adjacency(df, id_to_idx, contact_weights, n_persons)
    del df

    finite_times = first_contact_time[np.isfinite(first_contact_time)]
    t_split     = float(np.percentile(finite_times, train_ratio * 100))
    t_split_str = pd.Timestamp(t_split, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    print(f"\n→ Temporal split (train_ratio={train_ratio}): {t_split_str}")

    infected_dict = load_infections()

    diag_ts = np.full(n_persons, np.inf, dtype=np.float64)
    for dev_id, idx in id_to_idx.items():
        if str(dev_id) in infected_dict:
            diag_ts[idx] = infected_dict[str(dev_id)]

    labels_temporal = np.zeros(n_persons, dtype=np.int32)
    causal_mask     = (labels_binary == 1)
    labels_temporal[causal_mask & (diag_ts <= t_split)] = 1
    labels_temporal[causal_mask & (diag_ts >  t_split)] = 2

    n_known  = int((labels_temporal == 1).sum())
    n_future = int((labels_temporal == 2).sum())
    print(f"  Known cases (train): {n_known:,}")
    print(f"  Future cases (test): {n_future:,}")

    print("\n→ Computing exposure scores ...")
    infected_known_mask          = labels_temporal == 1
    exposure_raw, exposure_norm  = compute_exposure_scores(adj, infected_known_mask)
    del adj

    eval_mask   = labels_temporal != 1
    proba_eval  = exposure_norm[eval_mask]
    labels_eval = (labels_temporal[eval_mask] == 2).astype(np.int32)

    n_pos_eval = int(labels_eval.sum())
    n_neg_eval = int((labels_eval == 0).sum())
    print(f"\n→ Evaluating {eval_mask.sum():,} users "
          f"({n_pos_eval:,} future cases, {n_neg_eval:,} negatives) ...")

    metrics = compute_metrics(proba_eval, labels_eval)
    print_metrics(metrics)

    recall_rows = recall_threshold_table(
        proba_eval, labels_eval,
        recall_targets=[0.5, 0.6, 0.7, 0.8, 0.9],
    )
    print_recall_table(recall_rows)

    out_dir = run_dir / "exposure_score"
    out_dir.mkdir(exist_ok=True)

    np.save(out_dir / "exposure_raw.npy",  exposure_raw)
    np.save(out_dir / "exposure_norm.npy", exposure_norm)

    results = {
        "tdlg_run":    args.tdlg_run,
        "train_ratio": train_ratio,
        "t_split":     t_split_str,
        "n_persons":   n_persons,
        "n_known":     n_known,
        "n_future":    n_future,
        "n_eval":      int(eval_mask.sum()),
        "metrics": {
            k: float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        },
        "recall_table": recall_rows,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\n✓ Results:    {out_dir / 'results.json'}")
    print(f"✓ Raw scores:  {out_dir / 'exposure_raw.npy'}")
    print(f"✓ Scaled scores: {out_dir / 'exposure_norm.npy'}")

    if not args.no_plot:
        print("\n→ Generating plots ...")
        save_all_plots(
            proba_eval, labels_eval, metrics,
            method_name="TDLG exposure score (option B)",
            t_split_str=t_split_str,
            run_dir=out_dir,
        )

    print(f"\n{'='*60}")
    print(f"✓ Done — {out_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
