# Plot classification results and TDLG embeddings.

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)


def save_roc_plot(
    proba: np.ndarray,
    labels: np.ndarray,
    metrics: dict,
    title: str,
    out_path: Path,
) -> None:
    auc = metrics["auc"]
    fpr, tpr, _ = roc_curve(labels, proba)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, label=f"Model (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved ROC curve to {out_path}")


def save_confusion_matrix(
    proba: np.ndarray,
    labels: np.ndarray,
    metrics: dict,
    title: str,
    out_path: Path,
) -> None:
    thr   = metrics.get("threshold", 0.5)
    preds = (proba >= thr).astype(int)
    cm    = confusion_matrix(labels, preds)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Negative", "Positive"])
    disp.plot(ax=ax, cmap="Blues", values_format=",d")
    ax.set_title(f"{title}\n(threshold = {thr:.3f})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved confusion matrix to {out_path}")


def save_proba_distribution(
    proba: np.ndarray,
    labels: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(proba[labels == 0], bins=80, alpha=0.6, label="Negative", color="#42A5F5", density=True)
    ax.hist(proba[labels == 1], bins=80, alpha=0.6, label="Positive", color="#E53935", density=True)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved score distribution to {out_path}")


def save_pr_curve(
    proba: np.ndarray,
    labels: np.ndarray,
    metrics: dict,
    title: str,
    out_path: Path,
) -> None:
    ap        = metrics["ap"]
    prevalence = float(labels.mean())
    prec, rec, _ = precision_recall_curve(labels, proba)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(rec, prec, color="#1565C0", linewidth=2.0, label=f"Model (AP = {ap:.4f})")
    ax.axhline(prevalence, color="gray", linestyle="--", linewidth=1.2,
               label=f"Random (prevalence = {prevalence:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, min(1.0, prec.max() * 3 + 0.02))
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved PR curve to {out_path}")


def save_all_plots(
    proba: np.ndarray,
    labels: np.ndarray,
    metrics: dict,
    method_name: str,
    t_split_str: str,
    run_dir: Path,
    suffix: str = "",
) -> None:
    base_title = (
        f"{method_name} — temporal split\n"
        f"Train/test split at {t_split_str}\n"
        f"AUC = {metrics['auc']:.4f}  |  AP = {metrics['ap']:.4f}  |  "
        f"F1 = {metrics.get('f1', float('nan')):.4f}  |  "
        f"MCC = {metrics.get('mcc', float('nan')):.4f}"
    )

    save_roc_plot(proba, labels, metrics,
                  f"ROC curve — {base_title}",
                  run_dir / f"roc_curve{suffix}.png")

    save_pr_curve(proba, labels, metrics,
                  f"Precision–recall curve — {base_title}",
                  run_dir / f"pr_curve{suffix}.png")

    save_confusion_matrix(proba, labels, metrics,
                          f"Confusion matrix — {method_name}",
                          run_dir / f"confusion_matrix{suffix}.png")

    save_proba_distribution(proba, labels,
                            f"Score distribution — {method_name}",
                            run_dir / f"score_distribution{suffix}.png")


def save_mean_pr_curve(
    fold_metrics: list[dict],
    method_name: str,
    run_dir: Path,
) -> None:
    from sklearn.metrics import precision_recall_curve

    recall_grid = np.linspace(0.0, 1.0, 200)
    prec_interp_list = []
    ap_list = []
    prevalence_list = []

    for m in fold_metrics:
        proba  = m.get("proba")
        labels = m.get("labels")
        if proba is None or labels is None or len(np.unique(labels)) < 2:
            continue

        prec, rec, _ = precision_recall_curve(labels, proba)
        prec = prec[::-1]
        rec  = rec[::-1]
        prec_i = np.interp(recall_grid, rec, prec)
        prec_interp_list.append(prec_i)
        ap_list.append(m["ap"])
        prevalence_list.append(float(labels.mean()))

    if not prec_interp_list:
        return

    prec_matrix = np.array(prec_interp_list)
    mean_prec   = prec_matrix.mean(axis=0)
    std_prec    = prec_matrix.std(axis=0)
    mean_ap     = float(np.mean(ap_list))
    mean_prev   = float(np.mean(prevalence_list))
    n_folds     = len(prec_interp_list)

    fig, ax = plt.subplots(figsize=(7, 6))

    for prec_i in prec_interp_list:
        ax.plot(recall_grid, prec_i, color="#90CAF9", alpha=0.35, linewidth=0.8)

    ax.plot(recall_grid, mean_prec, color="#1565C0", linewidth=2.0,
            label=f"Mean ({n_folds} folds, AP = {mean_ap:.4f})")
    ax.fill_between(recall_grid, mean_prec - std_prec, mean_prec + std_prec,
                    alpha=0.2, color="#1565C0", label="± 1 std")

    ax.axhline(mean_prev, color="gray", linestyle="--", linewidth=1.2,
               label=f"Random (prevalence = {mean_prev:.4f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, min(1.0, mean_prec.max() * 3 + 0.02))
    ax.set_title(f"Mean precision–recall curve — {method_name}\n"
                 f"Mean AP = {mean_ap:.4f}  |  {n_folds} folds")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = run_dir / "pr_curve_mean.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved mean PR curve to {out_path}")


def save_learning_curve_plot(
    curve_data: dict,
    fold_info: dict,
    run_dir: Path,
) -> None:
    fold_idx    = fold_info.get("fold", 0)
    train_until = fold_info.get("t_train_end", "?")
    test_until  = fold_info.get("t_test_end",  "?")

    epochs      = curve_data["epochs"]
    loss        = curve_data["loss"]
    eval_epochs = curve_data["eval_epochs"]
    auc_vals    = curve_data["auc"]
    ap_vals     = curve_data["ap"]

    fig, (ax_loss, ax_metrics) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    ax_loss.plot(epochs, loss, color="#1565C0", linewidth=1.5, label="Train loss")
    ax_loss.set_ylabel("Loss (BCE)")
    ax_loss.set_title(
        f"Learning curve — fold {fold_idx + 1}\n"
        f"Train → {train_until}  |  Test → {test_until}",
        fontsize=11,
    )
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=9)

    ax_metrics.plot(eval_epochs, auc_vals, color="#E53935", linewidth=1.5,
                    marker="o", markersize=4, label="AUC (test)")
    ax_metrics.plot(eval_epochs, ap_vals,  color="#FB8C00", linewidth=1.5,
                    marker="s", markersize=4, label="Avg Precision (test)", linestyle="--")
    ax_metrics.set_xlabel("Epoch")
    ax_metrics.set_ylabel("Test metric")
    ax_metrics.set_ylim(0, 1)
    ax_metrics.grid(True, alpha=0.3)
    ax_metrics.legend(fontsize=9)

    if auc_vals:
        best_idx = int(np.argmax(auc_vals))
        ax_metrics.annotate(
            f"max AUC = {auc_vals[best_idx]:.4f}",
            xy=(eval_epochs[best_idx], auc_vals[best_idx]),
            xytext=(10, -15), textcoords="offset points",
            fontsize=8, color="#E53935",
            arrowprops=dict(arrowstyle="->", color="#E53935", lw=1.0),
        )

    plt.tight_layout()
    out_path = run_dir / f"learning_curve_fold{fold_idx}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved learning curve to {out_path}")


def save_embedding_plot(
    n_emb: np.ndarray,
    labels: np.ndarray,
    out_dir: Path,
    method: str = "auto",
    max_points: int = 50_000,
) -> None:
    labels = np.asarray(labels, dtype=np.int32)
    n_total = len(n_emb)

    if n_total > max_points:
        infected_idx = np.where(labels > 0)[0]
        healthy_idx  = np.where(labels == 0)[0]
        n_healthy_keep = max_points - len(infected_idx)
        rng = np.random.default_rng(42)
        if n_healthy_keep > 0 and len(healthy_idx) > n_healthy_keep:
            healthy_idx = rng.choice(healthy_idx, size=n_healthy_keep, replace=False)
        keep_idx = np.concatenate([infected_idx, healthy_idx])
        keep_idx.sort()
        n_emb  = n_emb[keep_idx]
        labels = labels[keep_idx]
        print(f"  (sampled {len(keep_idx):,} of {n_total:,} points)")

    coords_2d, method_used = _reduce_2d(n_emb, method)

    _save_embedding_png(coords_2d, labels, method_used, n_total, out_dir)

    _save_embedding_html(coords_2d, labels, method_used, n_total, out_dir)


def _reduce_2d(
    n_emb: np.ndarray,
    method: str,
) -> tuple[np.ndarray, str]:
    if method in ("auto", "umap"):
        try:
            import umap
            print("→ Reducing dimensions with UMAP ...")
            reducer = umap.UMAP(n_components=2, random_state=42, n_jobs=1)
            coords = reducer.fit_transform(n_emb)
            print("✓ UMAP complete")
            return coords, "UMAP"
        except ImportError:
            if method == "umap":
                raise ImportError(
                    "Install umap-learn to enable UMAP."
                )
            print("  (umap-learn unavailable, using t-SNE)")

    from sklearn.manifold import TSNE
    perplexity = min(30, len(n_emb) - 1)
    print(f"→ Reducing dimensions with t-SNE (perplexity={perplexity}) ...")
    coords = TSNE(
        n_components=2, perplexity=perplexity, random_state=42, n_jobs=-1
    ).fit_transform(n_emb)
    print("✓ t-SNE complete")
    return coords, "t-SNE"


def _save_embedding_png(
    coords: np.ndarray,
    labels: np.ndarray,
    method_used: str,
    n_total: int,
    out_dir: Path,
) -> None:
    mask_healthy      = labels == 0
    mask_inf_known    = labels == 1
    mask_inf_future   = labels == 2

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(
        coords[mask_healthy, 0], coords[mask_healthy, 1],
        c="#90CAF9", alpha=0.2, s=4, label=f"No recorded diagnosis ({mask_healthy.sum():,})",
        linewidths=0,
    )
    ax.scatter(
        coords[mask_inf_known, 0], coords[mask_inf_known, 1],
        c="#FFA726", alpha=0.8, s=14, label=f"Known cases — train ({mask_inf_known.sum():,})",
        linewidths=0,
    )
    ax.scatter(
        coords[mask_inf_future, 0], coords[mask_inf_future, 1],
        c="#E53935", alpha=0.9, s=18, label=f"Future cases — test ({mask_inf_future.sum():,})",
        linewidths=0, marker="*",
    )

    n_shown = len(labels)
    suffix  = f" (sample of {n_shown:,}/{n_total:,})" if n_shown < n_total else ""
    ax.set_title(f"TDLG embeddings — {method_used}{suffix}\n"
                 f"Do future cases cluster with known cases?", fontsize=13)
    ax.set_xlabel(f"{method_used} dim 1")
    ax.set_ylabel(f"{method_used} dim 2")
    ax.legend(markerscale=2.5, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()

    out_path = out_dir / "embedding_viz.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved PNG visualization to {out_path}")


def _save_embedding_html(
    coords: np.ndarray,
    labels: np.ndarray,
    method_used: str,
    n_total: int,
    out_dir: Path,
) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  (Plotly unavailable, skipping HTML output. Install plotly to enable it.)")
        return

    mask_healthy    = labels == 0
    mask_inf_known  = labels == 1
    mask_inf_future = labels == 2
    n_shown         = len(labels)
    suffix          = f" (sample of {n_shown:,}/{n_total:,})" if n_shown < n_total else ""

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=coords[mask_healthy, 0].tolist(),
        y=coords[mask_healthy, 1].tolist(),
        mode="markers",
        marker=dict(color="#90CAF9", size=4, opacity=0.25),
        name=f"No recorded diagnosis ({mask_healthy.sum():,})",
    ))
    fig.add_trace(go.Scattergl(
        x=coords[mask_inf_known, 0].tolist(),
        y=coords[mask_inf_known, 1].tolist(),
        mode="markers",
        marker=dict(color="#FFA726", size=7, opacity=0.85),
        name=f"Known cases — train ({mask_inf_known.sum():,})",
    ))
    fig.add_trace(go.Scattergl(
        x=coords[mask_inf_future, 0].tolist(),
        y=coords[mask_inf_future, 1].tolist(),
        mode="markers",
        marker=dict(color="#E53935", size=10, opacity=0.9, symbol="star"),
        name=f"Future cases — test ({mask_inf_future.sum():,})",
    ))
    fig.update_layout(
        title=f"TDLG embeddings — {method_used}{suffix}<br>Do future cases cluster with known cases?",
        xaxis_title=f"{method_used} dim 1",
        yaxis_title=f"{method_used} dim 2",
        legend=dict(itemsizing="constant"),
        width=900, height=750,
    )

    out_path = out_dir / "embedding_viz.html"
    fig.write_html(str(out_path))
    print(f"✓ Saved HTML visualization to {out_path}")
