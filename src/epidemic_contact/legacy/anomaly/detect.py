# Rank unusual nodes with Local Outlier Factor or Isolation Forest.

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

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

N_MANUAL_FEATURES = 6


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


def normalize_anomaly_score(raw: np.ndarray) -> np.ndarray:
    s = -raw.astype(np.float32)
    mn, mx = s.min(), s.max()
    return (s - mn) / (mx - mn + 1e-8)


def run_lof(
    X_train: np.ndarray,
    X_test: np.ndarray,
    n_neighbors: int,
) -> np.ndarray:
    print(f"  → LOF (n_neighbors={n_neighbors}, novelty=True) ...")
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True, n_jobs=-1)
    lof.fit(X_train)
    scores = normalize_anomaly_score(lof.score_samples(X_test))
    print(f"  ✓ LOF : score min={scores.min():.4f}  max={scores.max():.4f}  "
          f"mean={scores.mean():.4f}")
    return scores


def run_isoforest(
    X_train: np.ndarray,
    X_test: np.ndarray,
    n_estimators: int,
) -> np.ndarray:
    print(f"  → IsolationForest (n_estimators={n_estimators}) ...")
    iso = IsolationForest(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    iso.fit(X_train)
    scores = normalize_anomaly_score(iso.score_samples(X_test))
    print(f"  ✓ IsoForest : score min={scores.min():.4f}  max={scores.max():.4f}  "
          f"mean={scores.mean():.4f}")
    return scores


def save_results(
    fold_results: list[dict[str, dict]],
    fold_infos: list[dict],
    run_dir: Path,
    feature_desc: str,
    methods: list[str],
    n_folds: int,
) -> None:
    _skip = {"proba", "labels"}
    output = {
        "method":    "AnomalyDetection",
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "features":  feature_desc,
        "cv_folds":  n_folds,
        "results":   {},
    }
    for method in methods:
        label = method.upper()
        method_fold_metrics = [fold_res[label] for fold_res in fold_results if label in fold_res]
        output["results"][label] = {
            "folds": [
                {
                    "fold":        fi["fold"],
                    "n_train":     fi["n_train"],
                    "n_test":      fi["n_test"],
                    "train_until": fi["t_train_end"],
                    "test_until":  fi["t_test_end"],
                    "metrics":     {k: round(v, 6) for k, v in m.items() if k not in _skip and isinstance(v, float)},
                }
                for fi, m in zip(fold_infos, method_fold_metrics)
            ],
        }
        if len(method_fold_metrics) > 1:
            agg = aggregate_fold_metrics(method_fold_metrics)
            output["results"][label]["aggregated"] = {
                k: round(v, 6) for k, v in agg.items() if isinstance(v, float)
            }
    out_path = run_dir / "results.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"✓ Results saved to {out_path}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Detect anomalies in the contact graph",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
  uv run python -m epidemic_contact.legacy.anomaly.detect --config configs/anomaly/peak_2020_base.yaml
  uv run python -m epidemic_contact.legacy.anomaly.detect --run peak_2020_base
  uv run python -m epidemic_contact.legacy.anomaly.detect --run peak_2020_base --method lof
""",
    )
    p.add_argument("--config",         type=str,   default=None, metavar="YAML",
                   help="YAML configuration file (configs/anomaly/*.yaml)")
    p.add_argument("--run",            type=str,   default=None, metavar="EXPERIMENT",
                   help="GNN experiment under output/runs/gnn/ (default: latest)")
    p.add_argument("--method",         type=str,   default="both",
                   choices=["lof", "isoforest", "both"])
    p.add_argument("--features",       type=str,   default="manual",
                   choices=["manual", "all"])
    p.add_argument("--n-neighbors",    type=int,   default=20)
    p.add_argument("--n-estimators",   type=int,   default=100)
    p.add_argument("--train-ratio",    type=float, default=0.7)
    p.add_argument("--cv-folds",       type=int,   default=4,
                   help="Number of temporal folds (1 for a single split, default: 4)")
    p.add_argument("--no-plot",        action="store_true")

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
    print(f"Anomaly detection — {run_dir.name}")
    print(f"Results → {out_dir}")
    print(f"{'='*60}")

    data = torch.load(graph_path, weights_only=False)
    print(f"✓ Loaded graph with {data.num_nodes:,} nodes and {data.edge_index.shape[1]:,} edges")
    print(f"  Node features: {data.x.shape[1]}  |  Positive labels: {data.y.sum().item():,}")

    X_full = data.x.numpy()
    if args.features == "manual":
        X = X_full[:, -N_MANUAL_FEATURES:]
        feature_desc = f"handcrafted (last {N_MANUAL_FEATURES} of {X_full.shape[1]} columns)"
    else:
        X = X_full
        feature_desc = f"all ({X_full.shape[1]} dimensions)"
    print(f"  Selected features: {feature_desc}  →  X.shape = {X.shape}")

    methods_list = ["lof", "isoforest"] if args.method == "both" else [args.method]
    feat_suffix  = "manual" if args.features == "manual" else "all"

    splits = sliding_window_splits(
        data.first_contact_time, data.num_nodes, args.cv_folds, args.train_ratio,
    )
    print(f"\n  Sliding window CV : {len(splits)} fold(s)")

    fold_results: list[dict] = []
    fold_infos:   list[dict] = []
    last_scores:  dict = {}
    last_y_test:  np.ndarray | None = None
    last_fi:      dict | None = None

    for train_mask, test_mask, fold_info in splits:
        fi = fold_info
        n_infected_test = int(data.y[test_mask].sum())
        print(f"\n── Fold {fi['fold']+1}/{fi['n_folds']}  —  "
              f"Train through {fi['t_train_end']}  |  Test through {fi['t_test_end']}")
        print(f"  Train: {fi['n_train']:,} nodes  |  Test: {fi['n_test']:,} nodes  "
              f"({n_infected_test:,} positives)")

        if n_infected_test == 0:
            print("  ⚠  No positives in the test set. Skipping this fold.")
            continue

        X_train = X[train_mask.numpy()]
        X_test  = X[test_mask.numpy()]
        y_test  = data.y[test_mask].numpy().astype(np.int32)

        fold_res: dict[str, dict] = {}
        for method in methods_list:
            print(f"\n→ {method.upper()} ...")
            scores = (
                run_lof(X_train, X_test, args.n_neighbors)
                if method == "lof"
                else run_isoforest(X_train, X_test, args.n_estimators)
            )
            label           = method.upper()
            metrics         = compute_metrics(scores, y_test)
            fold_res[label] = metrics
            last_scores[label] = scores
            print_metrics(metrics)

        fold_results.append(fold_res)
        fold_infos.append(fi)
        last_y_test = y_test
        last_fi     = fi

    if not fold_results:
        raise RuntimeError("No usable folds.")

    if args.cv_folds > 1:
        for method in methods_list:
            label = method.upper()
            agg   = aggregate_fold_metrics([fr[label] for fr in fold_results if label in fr])
            print_cv_summary(agg, len(fold_results))

    save_results(fold_results, fold_infos, out_dir, feature_desc, methods_list, args.cv_folds)

    if not args.no_plot and last_y_test is not None and last_fi is not None:
        t_split_str = f"{last_fi['t_train_end']} (fold {last_fi['fold']})"
        for label, scores in last_scores.items():
            save_all_plots(
                proba=scores,
                labels=last_y_test,
                metrics=fold_results[-1][label],
                method_name=f"Anomaly detection: {label} (features={feat_suffix})",
                t_split_str=t_split_str,
                run_dir=out_dir,
                suffix=f"_{label.lower()}_{feat_suffix}",
            )

    print(f"\n{'='*60}")
    print(f"✓ Done — {out_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
