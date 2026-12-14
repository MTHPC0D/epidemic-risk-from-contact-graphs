# Evaluate saved fold_probas.npz scores at maximum F1, maximum MCC, target recall and top-k budgets.

import argparse

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
)

from epidemic_contact.config import RUNS_DIR

GNN_DIR = RUNS_DIR / "gnn"


def find_threshold(proba: np.ndarray, labels: np.ndarray, criterion: str) -> tuple[float, dict]:
    order   = np.argsort(proba)[::-1]
    p_sorted = proba[order]
    l_sorted = labels[order].astype(np.float64)

    P = labels.sum()
    N = len(labels) - P

    tp_arr = np.cumsum(l_sorted)
    fp_arr = np.cumsum(1 - l_sorted)
    fn_arr = P - tp_arr
    tn_arr = N - fp_arr

    with np.errstate(divide="ignore", invalid="ignore"):
        if criterion == "f1":
            prec  = np.where(tp_arr + fp_arr > 0, tp_arr / (tp_arr + fp_arr), 0.0)
            rec   = np.where(P > 0, tp_arr / P, 0.0)
            denom = prec + rec
            scores = np.where(denom > 0, 2 * prec * rec / denom, 0.0)
        elif criterion == "recall":
            scores = tp_arr / P
        elif criterion == "mcc":
            num   = tp_arr * tn_arr - fp_arr * fn_arr
            denom = np.sqrt((tp_arr + fp_arr) * (tp_arr + fn_arr) *
                            (tn_arr + fp_arr) * (tn_arr + fn_arr))
            scores = np.where(denom > 0, num / denom, 0.0)
        else:
            raise ValueError(f"Unknown criterion: {criterion!r}")

    best_idx = int(np.argmax(scores))
    best_thr = float(p_sorted[best_idx])

    tp = int(tp_arr[best_idx])
    fp = int(fp_arr[best_idx])
    fn = int(fn_arr[best_idx])
    tn = int(tn_arr[best_idx])

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    num  = tp * tn - fp * fn
    den  = ((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)) ** 0.5
    mcc  = num / den if den > 0 else 0.0

    return best_thr, {
        "threshold": round(best_thr, 6),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4),
        "recall":    round(rec, 4),
        "f1":        round(f1, 4),
        "mcc":       round(mcc, 4),
    }


def find_threshold_at_recall(
    proba: np.ndarray,
    labels: np.ndarray,
    target_recall: float,
) -> tuple[float, dict]:
    prec_arr, rec_arr, thr_arr = precision_recall_curve(labels, proba)
    idx = int(np.argmin(np.abs(rec_arr[:-1] - target_recall)))
    best_thr = float(thr_arr[idx])

    preds = (proba >= best_thr).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    num  = tp * tn - fp * fn
    den  = ((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)) ** 0.5
    mcc  = num / den if den > 0 else 0.0

    return best_thr, {
        "threshold": round(best_thr, 6),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4),
        "recall":    round(rec, 4),
        "f1":        round(f1, 4),
        "mcc":       round(mcc, 4),
    }


def find_threshold_at_k(
    proba: np.ndarray,
    labels: np.ndarray,
    k: int,
) -> tuple[float, dict]:
    order    = np.argsort(proba)[::-1]
    topk_idx = order[:k]

    P  = int(labels.sum())
    tp = int(labels[topk_idx].sum())
    fp = k - tp
    fn = P - tp
    tn = len(labels) - k - fn

    best_thr = float(proba[order[k - 1]])
    prec = tp / k if k > 0 else 0.0
    rec  = tp / P if P > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    num  = tp * tn - fp * fn
    den  = ((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)) ** 0.5
    mcc  = num / den if den > 0 else 0.0

    return best_thr, {
        "threshold": round(best_thr, 6),
        "k": k,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4),
        "recall":    round(rec, 4),
        "f1":        round(f1, 4),
        "mcc":       round(mcc, 4),
    }


def find_threshold_at_topk_recall(
    proba: np.ndarray,
    labels: np.ndarray,
    target_recall: float,
) -> tuple[float, dict]:
    P       = int(labels.sum())
    order   = np.argsort(proba)[::-1]
    l_sorted = labels[order]
    p_sorted = proba[order]

    cumulative_tp = np.cumsum(l_sorted)
    recalls  = cumulative_tp / P

    hits = np.where(recalls >= target_recall)[0]
    if len(hits) == 0:
        idx = len(recalls) - 1
    else:
        idx = int(hits[0])

    best_thr = float(p_sorted[idx])
    k        = idx + 1

    tp = int(cumulative_tp[idx])
    fp = k - tp
    fn = P - tp
    tn = len(labels) - k - fn

    prec = tp / k if k > 0 else 0.0
    rec  = tp / P if P > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    num  = tp * tn - fp * fn
    den  = ((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)) ** 0.5
    mcc  = num / den if den > 0 else 0.0

    return best_thr, {
        "threshold": round(best_thr, 6),
        "k": k,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4),
        "recall":    round(rec, 4),
        "f1":        round(f1, 4),
        "mcc":       round(mcc, 4),
    }


def plot_confusion(
    labels: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    title: str,
    metrics: dict,
    ax: plt.Axes,
) -> None:
    preds = (proba >= threshold).astype(int)
    cm    = confusion_matrix(labels, preds)

    disp = ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"])
    disp.plot(ax=ax, cmap="Blues", values_format=",d", colorbar=False)

    ax.set_title(
        f"{title}\n"
        f"threshold={threshold:.3f}  |  P={metrics['precision']:.3f}  "
        f"R={metrics['recall']:.3f}  F1={metrics['f1']:.3f}  MCC={metrics['mcc']:.3f}",
        fontsize=9,
    )


def main():
    p = argparse.ArgumentParser(description="Evaluate multiple thresholds using fold_probas.npz")
    p.add_argument("--run", type=str, required=True,
                   help="GNN run name under output/runs/gnn/<run>/")
    args = p.parse_args()

    run_dir   = GNN_DIR / args.run
    npz_path  = run_dir / "fold_probas.npz"

    if not npz_path.exists():
        raise FileNotFoundError(
            f"Missing fold_probas.npz at {npz_path}\n"
            f"Rerun training to generate this file."
        )

    payload = np.load(npz_path)
    proba   = payload["proba"]
    labels  = payload["labels"]

    print(f"✓ Loaded probabilities for {len(proba):,} nodes | {int(labels.sum()):,} positives")

    criteria = [
        ("f1",        "Max F1"),
        ("recall_20", "Recall = 20%"),
        ("recall_30", "Recall = 30%"),
        ("recall_40", "Recall = 40%"),
    ]

    RECALL_TARGETS = {"recall_20": 0.20, "recall_30": 0.30, "recall_40": 0.40}

    results = {}
    for key, label in criteria:
        if key in RECALL_TARGETS:
            thr, metrics = find_threshold_at_recall(proba, labels, target_recall=RECALL_TARGETS[key])
        else:
            thr, metrics = find_threshold(proba, labels, key)
        results[key] = (thr, metrics, label)
        print(f"\n{label} (threshold={thr:.3f}):")
        print(f"  TP={metrics['tp']:,}  FP={metrics['fp']:,}  "
              f"FN={metrics['fn']:,}  TN={metrics['tn']:,}")
        print(f"  Precision={metrics['precision']:.4f}  Recall={metrics['recall']:.4f}  "
              f"F1={metrics['f1']:.4f}  MCC={metrics['mcc']:.4f}")

    from sklearn.metrics import precision_recall_curve as prc
    prec_curve, rec_curve, _ = prc(labels, proba)
    prevalence = float(labels.mean())

    fig, axes = plt.subplots(2, 4, figsize=(20, 11))
    fig.suptitle(
        f"Threshold comparison — {args.run}\n"
        f"({int(labels.sum()):,} positives / {len(labels):,} nodes"
        f" — prevalence {100*prevalence:.2f}%)",
        fontsize=12,
    )

    colors = {
        "f1":        "#1565C0",
        "mcc":       "#6A1B9A",
        "recall":    "#C62828",
        "recall_20": "#2E7D32",
        "recall_30": "#F57F17",
        "recall_40": "#00838F",
    }

    for col, (key, label) in enumerate(criteria):
        thr, metrics, display_label = results[key]
        color = colors[key]

        plot_confusion(labels, proba, thr, display_label, metrics, axes[0, col])

        ax_pr = axes[1, col]
        ax_pr.plot(rec_curve, prec_curve, color="#90CAF9", linewidth=1.5, label="PR curve")
        ax_pr.axhline(prevalence, color="gray", linestyle="--", linewidth=1.0,
                      label=f"Random ({prevalence:.4f})")

        point_prec = metrics["precision"]
        point_rec  = metrics["recall"]
        ax_pr.scatter([point_rec], [point_prec], color=color, s=120, zorder=5,
                      label=f"{display_label}\n(P={point_prec:.3f}, R={point_rec:.3f})")
        ax_pr.annotate(
            f"threshold={thr:.3f}",
            xy=(point_rec, point_prec),
            xytext=(10, 8), textcoords="offset points",
            fontsize=8, color=color,
            arrowprops=dict(arrowstyle="->", color=color, lw=1.0),
        )

        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_xlim(0.0, 1.0)
        ax_pr.set_ylim(0.0, min(1.0, prec_curve.max() * 2.5 + 0.02))
        ax_pr.legend(fontsize=8)
        ax_pr.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = run_dir / "confusion_matrix_thresholds.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n✓ Saved target recall plot to {out_path}")

    topk_budgets = [
        ("f1",    None,  "Max F1",      "#1565C0"),
        ("k500",  500,   "k = 500",     "#2E7D32"),
        ("k1000", 1000,  "k = 1,000",   "#F57F17"),
        ("k2000", 2000,  "k = 2,000",   "#00838F"),
    ]

    print("\n── Fixed top-k budget ──")
    results_topk = {}
    for key, k_val, label, _ in topk_budgets:
        if k_val is not None:
            thr, metrics = find_threshold_at_k(proba, labels, k_val)
            print(f"\n{label} (k={k_val:,}, threshold={thr:.3f}):")
        else:
            thr, metrics = find_threshold(proba, labels, "f1")
            print(f"\n{label} (threshold={thr:.3f}):")
        results_topk[key] = (thr, metrics, label)
        print(f"  TP={metrics['tp']:,}  FP={metrics['fp']:,}  "
              f"FN={metrics['fn']:,}  TN={metrics['tn']:,}")
        print(f"  Precision={metrics['precision']:.4f}  Recall={metrics['recall']:.4f}  "
              f"F1={metrics['f1']:.4f}  MCC={metrics['mcc']:.4f}")

    fig2, axes2 = plt.subplots(2, 4, figsize=(20, 11))
    fig2.suptitle(
        f"Top-k analysis at a fixed budget — {args.run}\n"
        f"({int(labels.sum()):,} positives / {len(labels):,} nodes"
        f" — prevalence {100*prevalence:.2f}%)\n"
        f"How many of the k users receiving an alert are positive?",
        fontsize=11,
    )

    for col, (key, k_val, label, color) in enumerate(topk_budgets):
        thr, metrics, display_label = results_topk[key]
        k_str = f"  k={k_val:,}" if k_val else ""

        plot_confusion(labels, proba, thr, display_label, metrics, axes2[0, col])

        ax_pr = axes2[1, col]
        ax_pr.plot(rec_curve, prec_curve, color="#90CAF9", linewidth=1.5, label="PR curve")
        ax_pr.axhline(prevalence, color="gray", linestyle="--", linewidth=1.0,
                      label=f"Random ({prevalence:.4f})")
        point_prec = metrics["precision"]
        point_rec  = metrics["recall"]
        ax_pr.scatter([point_rec], [point_prec], color=color, s=120, zorder=5,
                      label=f"{display_label}\n(P={point_prec:.3f}, R={point_rec:.3f}){k_str}")
        ax_pr.annotate(
            f"threshold={thr:.3f}{k_str}",
            xy=(point_rec, point_prec),
            xytext=(10, 8), textcoords="offset points",
            fontsize=8, color=color,
            arrowprops=dict(arrowstyle="->", color=color, lw=1.0),
        )
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_xlim(0.0, 1.0)
        ax_pr.set_ylim(0.0, min(1.0, prec_curve.max() * 2.5 + 0.02))
        ax_pr.legend(fontsize=8)
        ax_pr.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path2 = run_dir / "confusion_matrix_thresholds_topk.png"
    plt.savefig(out_path2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n✓ Saved top-k plot to {out_path2}")


if __name__ == "__main__":
    main()
