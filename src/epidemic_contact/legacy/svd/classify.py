# Fit logistic regression to SVD embeddings with expanding-window cross-validation.

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay
from sklearn.preprocessing import StandardScaler

from epidemic_contact.config import RUNS_DIR
from epidemic_contact.legacy.metrics.evaluate import (
    aggregate_fold_metrics,
    compute_metrics,
    print_cv_summary,
    print_metrics,
    sliding_window_splits,
)

SVD_DIR = RUNS_DIR / "svd"


def get_run_dir(run_name: str | None) -> Path:
    if run_name:
        run_dir = SVD_DIR / run_name
        if not run_dir.exists():
            raise FileNotFoundError(
                f"Run '{run_name}' not found in {SVD_DIR}.\n"
                f"Available runs: {[d.name for d in SVD_DIR.iterdir() if d.is_dir()] if SVD_DIR.exists() else []}"
            )
        return run_dir
    if not SVD_DIR.exists() or not any(SVD_DIR.iterdir()):
        raise FileNotFoundError(
            f"No runs found in {SVD_DIR}.\n"
            "First run: uv run python -m epidemic_contact.legacy.svd.build_spectral --config configs/svd/peak_2020.yaml"
        )
    return sorted(SVD_DIR.iterdir(), key=lambda d: d.stat().st_mtime)[-1]


def load_embeddings(features: str, run_dir: Path):
    meta_path = run_dir / "spectral_meta.npz"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"File not found: {meta_path}.\n"
            "First run: uv run python -m epidemic_contact.legacy.svd.build_spectral --config configs/svd/peak_2020.yaml"
        )

    meta  = np.load(meta_path, allow_pickle=True)
    times = meta["times"].astype(np.float64)

    if features == "e_emb":
        X = meta["e_emb"].astype(np.float32)
        y = meta["infected_edge"].astype(np.int32)
        print(f"✓ e_emb: {X.shape}  |  positive contacts: {y.sum():,}/{len(y):,}")
    elif features == "n_emb":
        X          = meta["n_emb"].astype(np.float32)
        device_ids = meta["device_ids"]
        edge_idcs  = meta["edge_idcs"]
        inf_edge   = meta["infected_edge"].astype(bool)

        infected_nodes: set = set()
        for idx in np.where(inf_edge)[0]:
            infected_nodes.add(int(edge_idcs[idx, 0]))
            infected_nodes.add(int(edge_idcs[idx, 1]))

        y = np.array(
            [1 if i in infected_nodes else 0 for i in range(len(device_ids))],
            dtype=np.int32,
        )
        node_min_time = np.full(len(device_ids), np.inf)
        for contact_i, (u, v) in enumerate(edge_idcs):
            t = times[contact_i]
            if t < node_min_time[u]: node_min_time[u] = t
            if t < node_min_time[v]: node_min_time[v] = t
        node_min_time[node_min_time == np.inf] = times.min()
        times = node_min_time
        print(f"✓ n_emb: {X.shape}  |  positive users: {y.sum():,}/{len(y):,}")
    else:
        raise ValueError(f"Unknown features: {features!r}. Choose 'e_emb' or 'n_emb'.")

    return X, y, times


def run_fold(
    X: np.ndarray,
    y: np.ndarray,
    train_mask_np: np.ndarray,
    test_mask_np: np.ndarray,
    max_iter: int,
) -> dict:
    X_tr, y_tr = X[train_mask_np], y[train_mask_np]
    X_te, y_te = X[test_mask_np],  y[test_mask_np]

    scaler  = StandardScaler().fit(X_tr)
    X_tr_s  = scaler.transform(X_tr)
    X_te_s  = scaler.transform(X_te)

    clf = LogisticRegression(
        max_iter=max_iter,
        class_weight="balanced",
        solver="lbfgs",
    ).fit(X_tr_s, y_tr)

    proba   = clf.predict_proba(X_te_s)[:, 1]
    metrics = compute_metrics(proba, y_te)

    metrics["_clf"]    = clf
    metrics["_scaler"] = scaler
    metrics["_X_te_s"] = X_te_s
    metrics["_y_te"]   = y_te
    return metrics


def save_results(
    fold_metrics: list[dict],
    fold_infos: list[dict],
    args,
    features_name: str,
    run_dir: Path,
) -> None:
    n_folds = len(fold_metrics)
    agg     = aggregate_fold_metrics(fold_metrics) if n_folds > 1 else None

    _skip = {"proba", "labels", "_clf", "_scaler", "_X_te_s", "_y_te"}
    output = {
        "method":      "LogisticRegression",
        "features":    features_name,
        "generated":   datetime.now().strftime("%Y-%m-%d %H:%M"),
        "cv_folds":    n_folds,
        "train_ratio": args.train_ratio,
        "max_iter":    args.max_iter,
        "folds": [
            {
                "fold":        fi["fold"],
                "n_train":     fi["n_train"],
                "train_until": fi["t_train_end"],
                "test_until":  fi["t_test_end"],
                "metrics":     {k: round(v, 6) for k, v in m.items() if k not in _skip and isinstance(v, float)},
            }
            for m, fi in zip(fold_metrics, fold_infos)
        ],
    }
    if agg:
        output["aggregated"] = {k: round(v, 6) for k, v in agg.items() if isinstance(v, float)}

    out = run_dir / f"results_{features_name}.json"
    out.write_text(json.dumps(output, indent=2))
    print(f"✓ {out}")


def save_roc_plot(last_fold_metrics: dict, fold_info: dict, features_name: str, run_dir: Path) -> None:
    clf    = last_fold_metrics["_clf"]
    X_te_s = last_fold_metrics["_X_te_s"]
    y_te   = last_fold_metrics["_y_te"]

    fig, ax = plt.subplots(figsize=(7, 6))
    RocCurveDisplay.from_estimator(clf, X_te_s, y_te, ax=ax)
    ax.set_title(
        f"ROC curve — {features_name} (last fold)\n"
        f"Train through {fold_info['t_train_end']} — "
        f"Test through {fold_info['t_test_end']}\n"
        f"AUC = {last_fold_metrics.get('auc', float('nan')):.4f}"
    )
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = run_dir / f"classification_{features_name}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ {out}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Fit logistic regression to SVD embeddings with temporal cross-validation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
  uv run python -m epidemic_contact.legacy.svd.classify --config configs/svd/peak_2020.yaml
  uv run python -m epidemic_contact.legacy.svd.classify --run peak_2020
  uv run python -m epidemic_contact.legacy.svd.classify --run peak_2020 --cv-folds 1   # single split
  uv run python -m epidemic_contact.legacy.svd.classify --run peak_2020 --features n_emb
""",
    )
    p.add_argument("--run",         type=str,   default=None, metavar="EXPERIMENT")
    p.add_argument("--features",    choices=["e_emb", "n_emb"], default="e_emb")
    p.add_argument("--train-ratio", type=float, default=0.7,
                   help="Minimum training fraction for fold 0 (default: 0.7)")
    p.add_argument("--cv-folds",    type=int,   default=4,
                   help="Number of temporal folds (1 for a single split, default: 4)")
    p.add_argument("--max-iter",    type=int,   default=500)
    p.add_argument("--no-plot",     action="store_true")
    return p.parse_args()


def main():
    args    = parse_args()
    run_dir = get_run_dir(args.run)
    print(f"Run : {run_dir}")

    X, y, times = load_embeddings(args.features, run_dir)

    if len(np.unique(y)) < 2:
        print("⚠  Classification requires at least two classes.")
        return

    splits = sliding_window_splits(times, len(X), args.cv_folds, args.train_ratio)

    print(f"\n{'='*60}")
    print(f"Classification — {args.features}  |  {args.cv_folds} fold(s) CV")
    print(f"{'='*60}")

    fold_metrics: list[dict] = []
    fold_infos:   list[dict] = []

    for train_mask, test_mask, fold_info in splits:
        fi = fold_info
        print(f"\n── Fold {fi['fold']} ─────────────────────────────────────────")
        print(f"  Train: {fi['n_train']:,} samples through {fi['t_train_end']}")
        print(f"  Test:  {fi['n_test']:,} samples through {fi['t_test_end']}")

        if y[test_mask.numpy()].sum() == 0:
            print("  ⚠  No positives in the test set. Skipping fold.")
            continue

        m = run_fold(X, y, train_mask.numpy(), test_mask.numpy(), args.max_iter)
        print_metrics(m)

        fold_metrics.append(m)
        fold_infos.append(fi)

    if not fold_metrics:
        print("⚠  No usable folds.")
        return

    if args.cv_folds > 1:
        agg = aggregate_fold_metrics(fold_metrics)
        print_cv_summary(agg, len(fold_metrics))

    save_results(fold_metrics, fold_infos, args, args.features, run_dir)

    if not args.no_plot:
        save_roc_plot(fold_metrics[-1], fold_infos[-1], args.features, run_dir)


if __name__ == "__main__":
    main()
