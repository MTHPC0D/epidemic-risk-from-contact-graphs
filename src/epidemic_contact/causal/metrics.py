# Evaluation metrics (P10) and ranking at fixed alert budgets (P11).
#
# Choose the decision threshold on validation data and keep it fixed for testing.
# Never use test metrics for model or threshold selection.

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

TOPK_BUDGETS = (0.001, 0.005, 0.01, 0.02)


def best_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Select the threshold that maximizes F1 on validation data only."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))])


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray,
                    threshold: float) -> dict:
    n = len(y_true)
    n_pos = int(y_true.sum())
    prevalence = n_pos / max(n, 1)

    out = {
        "n_eligible":  n,
        "n_positives":  n_pos,
        "prevalence":  prevalence,
        "threshold":   float(threshold),
    }
    if n_pos == 0 or n_pos == n:
        out.update({k: float("nan") for k in
                    ("ap", "auc", "f1", "precision", "recall", "mcc", "lift_ap")})
        return out

    preds = (y_score >= threshold).astype(int)
    ap = float(average_precision_score(y_true, y_score))
    out.update({
        "ap":        ap,
        "auc":       float(roc_auc_score(y_true, y_score)),
        "f1":        float(f1_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall":    float(recall_score(y_true, preds, zero_division=0)),
        "mcc":       float(matthews_corrcoef(y_true, preds)),
        "lift_ap":   ap / max(prevalence, 1e-12),
    })
    return out


def topk_table(y_true: np.ndarray, y_score: np.ndarray,
               budgets: tuple[float, ...] = TOPK_BUDGETS) -> list[dict]:
    """P11 — Measure the yield of testing a fixed percentage of active users."""
    n = len(y_true)
    n_pos = int(y_true.sum())
    prevalence = n_pos / max(n, 1)
    order = np.argsort(y_score)[::-1]

    rows = []
    for b in budgets:
        k = max(1, int(round(b * n)))
        top = order[:k]
        tp = int(y_true[top].sum())
        prec = tp / k
        rows.append({
            "budget_pct":  100 * b,
            "n_alerts":   k,
            "true_positives": tp,
            "precision":   prec,
            "recall":      tp / max(n_pos, 1),
            "enrichment":  prec / max(prevalence, 1e-12),
        })
    return rows


def aggregate(runs: list[dict], keys: tuple[str, ...]) -> dict:
    """Compute the mean and standard deviation of each metric across folds or seeds."""
    out = {}
    for k in keys:
        vals = [r[k] for r in runs if k in r and not np.isnan(r[k])]
        out[f"{k}_mean"] = float(np.mean(vals)) if vals else float("nan")
        out[f"{k}_std"]  = float(np.std(vals))  if vals else float("nan")
        out[f"{k}_n"]    = len(vals)
    return out
