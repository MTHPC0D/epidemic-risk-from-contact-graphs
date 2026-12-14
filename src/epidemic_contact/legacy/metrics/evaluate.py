# Binary classification metrics and temporal splits for GNN, TDLG and baseline models.

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def temporal_split(
    times: torch.Tensor | np.ndarray,
    n: int,
    train_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    if isinstance(times, torch.Tensor):
        times_np = times.numpy()
    else:
        times_np = times

    order   = np.argsort(times_np)
    n_train = int(n * train_ratio)

    train_mask = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)
    train_mask[order[:n_train]] = True
    test_mask[order[n_train:]]  = True

    t_split     = float(times_np[order[n_train]])
    t_split_str = pd.Timestamp(t_split, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M UTC")

    return train_mask, test_mask, t_split_str


def sliding_window_splits(
    times: torch.Tensor | np.ndarray,
    n: int,
    n_folds: int,
    train_ratio: float,
) -> list[tuple[torch.Tensor, torch.Tensor, dict]]:
    if isinstance(times, torch.Tensor):
        times_np = times.numpy()
    else:
        times_np = np.asarray(times, dtype=np.float64)

    order       = np.argsort(times_np)
    test_ratio  = (1.0 - train_ratio) / max(n_folds, 1)

    splits = []
    for fold in range(n_folds):
        train_end_frac = train_ratio + fold * test_ratio
        test_end_frac  = train_end_frac + test_ratio

        n_train_end = min(int(n * train_end_frac), n - 1)
        n_test_end  = min(int(n * test_end_frac), n)

        train_idx = order[:n_train_end]
        test_idx  = order[n_train_end:n_test_end]

        if len(test_idx) == 0:
            continue

        train_mask = torch.zeros(n, dtype=torch.bool)
        test_mask  = torch.zeros(n, dtype=torch.bool)
        train_mask[train_idx] = True
        test_mask[test_idx]   = True

        def _ts(t: float) -> str:
            return pd.Timestamp(t, unit="s", tz="UTC").strftime("%Y-%m-%d")

        fold_info = {
            "fold":        fold,
            "n_folds":     n_folds,
            "n_train":     len(train_idx),
            "n_test":      len(test_idx),
            "train_pct":   100.0 * train_end_frac,
            "t_train_end": _ts(float(times_np[order[n_train_end - 1]])),
            "t_test_end":  _ts(float(times_np[order[n_test_end  - 1]])),
        }
        splits.append((train_mask, test_mask, fold_info))

    return splits


def calendar_window_splits(
    times: torch.Tensor | np.ndarray,
    n: int,
    window_days: int,
    initial_train_days: int,
) -> list[tuple[torch.Tensor, torch.Tensor, dict]]:
    if isinstance(times, torch.Tensor):
        times_np = times.numpy().astype(np.float64)
    else:
        times_np = np.asarray(times, dtype=np.float64)

    t_min     = float(times_np.min())
    t_max     = float(times_np.max())
    sec_per_day = 86400.0

    def _ts(t: float) -> str:
        return pd.Timestamp(t, unit="s", tz="UTC").strftime("%Y-%m-%d")

    splits = []
    fold   = 0
    while True:
        train_end = t_min + (initial_train_days + fold * window_days) * sec_per_day
        test_end  = train_end + window_days * sec_per_day

        if train_end >= t_max:
            break

        train_mask = torch.tensor(times_np < train_end, dtype=torch.bool)
        test_mask  = torch.tensor((times_np >= train_end) & (times_np < test_end), dtype=torch.bool)

        if test_mask.sum().item() == 0:
            break

        n_train = int(train_mask.sum().item())
        n_test  = int(test_mask.sum().item())

        fold_info = {
            "fold":        fold,
            "n_folds":     -1,
            "n_train":     n_train,
            "n_test":      n_test,
            "train_pct":   100.0 * n_train / max(n, 1),
            "t_train_end": _ts(train_end),
            "t_test_end":  _ts(min(test_end, t_max)),
        }
        splits.append((train_mask, test_mask, fold_info))
        fold += 1

    n_folds = len(splits)
    for train_mask, test_mask, fi in splits:
        fi["n_folds"] = n_folds

    return splits


def sliding_calendar_splits(
    times: torch.Tensor | np.ndarray,
    n: int,
    train_days: int,
    test_days: int,
    slide_days: int,
) -> list[tuple[torch.Tensor, torch.Tensor, dict]]:
    if isinstance(times, torch.Tensor):
        times_np = times.numpy().astype(np.float64)
    else:
        times_np = np.asarray(times, dtype=np.float64)

    t_min       = float(times_np.min())
    t_max       = float(times_np.max())
    sec_per_day = 86400.0

    def _ts(t: float) -> str:
        return pd.Timestamp(t, unit="s", tz="UTC").strftime("%Y-%m-%d")

    splits = []
    fold   = 0
    while True:
        train_start = t_min + fold * slide_days * sec_per_day
        train_end   = train_start + train_days  * sec_per_day
        test_end    = train_end   + test_days   * sec_per_day

        if train_start >= t_max:
            break

        train_mask = torch.tensor(
            (times_np >= train_start) & (times_np < train_end), dtype=torch.bool
        )
        test_mask  = torch.tensor(
            (times_np >= train_end) & (times_np < test_end), dtype=torch.bool
        )

        if test_mask.sum().item() == 0:
            fold += 1
            continue

        n_train = int(train_mask.sum().item())
        n_test  = int(test_mask.sum().item())

        fold_info = {
            "fold":          fold,
            "n_folds":       -1,
            "n_train":       n_train,
            "n_test":        n_test,
            "train_pct":     100.0 * n_train / max(n, 1),
            "t_train_start": _ts(train_start),
            "t_train_end":   _ts(train_end),
            "t_test_end":    _ts(min(test_end, t_max)),
        }
        splits.append((train_mask, test_mask, fold_info))
        fold += 1

    n_folds = len(splits)
    for _, _, fi in splits:
        fi["n_folds"] = n_folds

    return splits


def aggregate_fold_metrics(fold_metrics: list[dict]) -> dict:
    skip = {"proba", "labels", "k"}
    scalar_keys = [k for k in fold_metrics[0] if k not in skip]

    result: dict = {}
    for key in scalar_keys:
        vals = [
            m[key] for m in fold_metrics
            if key in m and not (isinstance(m[key], float) and np.isnan(m[key]))
        ]
        result[f"{key}_mean"] = float(np.mean(vals))  if vals else float("nan")
        result[f"{key}_std"]  = float(np.std(vals))   if vals else float("nan")

    result["k"] = fold_metrics[-1].get("k", None)
    return result


def print_cv_summary(agg: dict, n_folds: int) -> None:
    def row(label: str, key: str) -> None:
        mean = agg.get(f"{key}_mean", float("nan"))
        std  = agg.get(f"{key}_std",  float("nan"))
        print(f"  {label:<14}: {mean:.4f} ± {std:.4f}")

    print(f"\n  {'─'*52}")
    print(f"  Cross-validation summary ({n_folds} folds) — mean ± std")
    print(f"  {'─'*52}")
    row("ROC AUC",      "auc")
    row("Avg Prec",     "ap")
    row("F1",           "f1")
    row("Precision",    "precision")
    row("Recall",       "recall")
    row("MCC",          "mcc")
    row("Precision@1%", "prec_at_k")
    row("Recall@1%",    "rec_at_k")
    print(f"  {'─'*52}")


def compute_pos_weight(y_train: torch.Tensor) -> torch.Tensor:
    n_pos = float(y_train.sum().item())
    n_neg = float(len(y_train)) - n_pos
    if n_pos == 0:
        return torch.tensor(1.0)
    return torch.tensor(n_neg / n_pos, dtype=torch.float32)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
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


def compute_metrics(proba: np.ndarray, labels: np.ndarray) -> dict:
    if len(np.unique(labels)) < 2:
        return {"auc": float("nan"), "ap": float("nan")}

    prec_curve, rec_curve, thresholds = precision_recall_curve(labels, proba)
    f1_curve = (2 * prec_curve[:-1] * rec_curve[:-1]
                / np.maximum(prec_curve[:-1] + rec_curve[:-1], 1e-9))
    best_idx = int(np.argmax(f1_curve))
    best_thr = float(thresholds[best_idx])
    preds    = (proba >= best_thr).astype(int)

    k         = max(1, int(0.01 * len(labels)))
    top_k_idx = np.argsort(proba)[-k:]
    prec_at_k = float(labels[top_k_idx].sum() / k)
    rec_at_k  = float(labels[top_k_idx].sum() / max(labels.sum(), 1))

    return {
        "auc":       roc_auc_score(labels, proba),
        "ap":        average_precision_score(labels, proba),
        "f1":        f1_score(labels, preds, zero_division=0),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall":    recall_score(labels, preds, zero_division=0),
        "mcc":       matthews_corrcoef(labels, preds),
        "accuracy":  accuracy_score(labels, preds),
        "threshold": best_thr,
        "prec_at_k": prec_at_k,
        "rec_at_k":  rec_at_k,
        "k":         k,
        "proba":     proba,
        "labels":    labels,
    }


def print_metrics(metrics: dict) -> None:
    print(f"  ROC AUC      : {metrics['auc']:.4f}")
    print(f"  Avg Prec     : {metrics['ap']:.4f}")
    print(f"  F1           : {metrics.get('f1', float('nan')):.4f}  "
          f"[threshold = {metrics.get('threshold', float('nan')):.3f}]")
    print(f"  Precision    : {metrics.get('precision', float('nan')):.4f}")
    print(f"  Recall       : {metrics.get('recall', float('nan')):.4f}")
    print(f"  MCC          : {metrics.get('mcc', float('nan')):.4f}")
    print(f"  Accuracy     : {metrics.get('accuracy', float('nan')):.4f}  "
          f"(⚠ imbalanced classes)")
    print(f"  Precision@1% : {metrics.get('prec_at_k', float('nan')):.4f}  "
          f"(top {metrics.get('k', '?')} items)")
    print(f"  Recall@1%    : {metrics.get('rec_at_k', float('nan')):.4f}  "
          f"(top {metrics.get('k', '?')} items)")
