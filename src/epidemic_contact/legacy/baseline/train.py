# Logistic regression and LightGBM baselines for diagnosis prediction.

import argparse
import json
from datetime import datetime

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from epidemic_contact.config import RUNS_DIR
from epidemic_contact.config_loader import apply_yaml_defaults, load_yaml, save_run_config
from epidemic_contact.legacy.metrics.evaluate import (
    aggregate_fold_metrics,
    compute_metrics,
    print_cv_summary,
    print_metrics,
    sliding_window_splits,
)

BASELINE_DIR = RUNS_DIR / "baseline"
GNN_DIR      = RUNS_DIR / "gnn"


def load_graph(graph_run: str):
    graph_path = GNN_DIR / graph_run / "graph_pyg.pt"
    if not graph_path.exists():
        raise FileNotFoundError(
            f"Graph not found at {graph_path}\n"
            f"First run:\n"
            f"  uv run python -m epidemic_contact.legacy.gnn.build_graph --config configs/gnn/{graph_run}.yaml"
        )
    data = torch.load(graph_path, weights_only=False)
    x    = data.x.numpy()
    y    = data.y.numpy()
    t    = data.first_contact_time.numpy()
    print(f"✓ Loaded graph with {x.shape[0]:,} nodes, {x.shape[1]} features, "
          f"{int(y.sum()):,} positive labels ({100*y.mean():.2f}%)")
    return x, y, t


def train_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test:  np.ndarray,
    y_test:  np.ndarray,
) -> dict[str, dict]:
    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    scale_pos_weight = n_neg / max(n_pos, 1)

    scaler  = StandardScaler()
    x_tr_sc = scaler.fit_transform(x_train)
    x_te_sc = scaler.transform(x_test)

    lr = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
    )
    lr.fit(x_tr_sc, y_train)
    proba_lr = lr.predict_proba(x_te_sc)[:, 1]

    clf = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(x_train, y_train)
    proba_lgb = clf.predict_proba(x_test)[:, 1]

    return {
        "logreg": compute_metrics(proba_lr,  y_test),
        "lgbm":   compute_metrics(proba_lgb, y_test),
    }


def parse_args():
    p = argparse.ArgumentParser(
        description="Diagnosis prediction baselines (logistic regression and LightGBM)",
    )
    p.add_argument("--config",       type=str, default=None, metavar="YAML")
    p.add_argument("--experiment",   type=str, default=None)
    p.add_argument("--graph-run",    type=str, default=None)
    p.add_argument("--train-ratio",  type=float, default=0.7)
    p.add_argument("--cv-folds",     type=int,   default=4)

    pre, _ = p.parse_known_args()
    if pre.config:
        apply_yaml_defaults(p, pre.config)

    return p.parse_args()


def main():
    args = parse_args()

    if not args.experiment:
        raise ValueError("Specify --experiment directly or in --config")
    if not args.graph_run:
        raise ValueError("Specify --graph-run directly or in --config")

    cfg     = load_yaml(args.config) if args.config else {}
    run_dir = BASELINE_DIR / args.experiment
    run_dir.mkdir(parents=True, exist_ok=True)
    save_run_config(cfg, run_dir)

    print(f"\n{'='*55}")
    print("Baselines — LogisticRegression and LightGBM")
    print(f"Experiment: {args.experiment}")
    print(f"Graph:      {args.graph_run}")
    print(f"{'='*55}\n")

    x, y, t = load_graph(args.graph_run)
    n = len(y)

    splits = sliding_window_splits(
        torch.tensor(t), n, args.cv_folds, args.train_ratio
    )

    fold_metrics_lr  = []
    fold_metrics_lgb = []
    fold_infos       = []

    for train_mask, test_mask, fold_info in splits:
        fold = fold_info["fold"]
        tr   = train_mask.numpy().astype(bool)
        te   = test_mask.numpy().astype(bool)

        print(f"\n── Fold {fold + 1}/{args.cv_folds} "
              f"| train through {fold_info['t_train_end']} "
              f"| test through {fold_info['t_test_end']} ──")
        print(f"   Train: {tr.sum():,} nodes ({int(y[tr].sum())} positives)")
        print(f"   Test:  {te.sum():,} nodes ({int(y[te].sum())} positives)")

        results = train_fold(x[tr], y[tr], x[te], y[te])

        m_lr  = results["logreg"]
        m_lgb = results["lgbm"]

        print("\n  [LogReg]")
        print_metrics(m_lr)
        print("\n  [LightGBM]")
        print_metrics(m_lgb)

        fold_infos.append(fold_info)
        numeric_fold = {k: v for k, v in fold_info.items()
                        if k not in ("t_train_end", "t_test_end")}
        fold_metrics_lr.append({
            **{k: v for k, v in m_lr.items() if k not in ("proba", "labels")},
            **numeric_fold,
        })
        fold_metrics_lgb.append({
            **{k: v for k, v in m_lgb.items() if k not in ("proba", "labels")},
            **numeric_fold,
        })

    agg_lr  = aggregate_fold_metrics(fold_metrics_lr)
    agg_lgb = aggregate_fold_metrics(fold_metrics_lgb)

    print("\n[LogReg] ─────────────────────────────────────────────")
    print_cv_summary(agg_lr, args.cv_folds)
    print("\n[LightGBM] ───────────────────────────────────────────")
    print_cv_summary(agg_lgb, args.cv_folds)

    results_json = {
        "models":    ["LogisticRegression", "LightGBM"],
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "graph_run": args.graph_run,
        "data": {
            "n_nodes":       int(n),
            "node_features": int(x.shape[1]),
            "infected_total": int(y.sum()),
            "infected_pct":  round(100 * float(y.mean()), 4),
        },
        "hyperparameters": {
            "train_ratio": args.train_ratio,
            "cv_folds":    args.cv_folds,
            "logreg": {"class_weight": "balanced", "solver": "lbfgs"},
            "lgbm":   {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31},
        },
        "folds": [
            {
                "fold":           fold_infos[i]["fold"],
                "n_train":        fold_infos[i]["n_train"],
                "n_test":         fold_infos[i]["n_test"],
                "train_until":    fold_infos[i]["t_train_end"],
                "test_until":     fold_infos[i]["t_test_end"],
                "logreg_metrics": {k: round(float(v), 6) for k, v in fold_metrics_lr[i].items()
                                   if k not in ("proba", "labels", "fold", "n_folds",
                                                "n_train", "n_test", "t_train_end",
                                                "t_test_end", "train_pct")},
                "lgbm_metrics":   {k: round(float(v), 6) for k, v in fold_metrics_lgb[i].items()
                                   if k not in ("proba", "labels", "fold", "n_folds",
                                                "n_train", "n_test", "t_train_end",
                                                "t_test_end", "train_pct")},
            }
            for i, m in enumerate(fold_metrics_lr)
        ],
        "aggregated": {
            "logreg": agg_lr,
            "lgbm":   agg_lgb,
        },
    }

    out_path = run_dir / "results.json"
    out_path.write_text(json.dumps(results_json, indent=2, default=str))
    print(f"\n✓ Results saved to {out_path}")


if __name__ == "__main__":
    main()
