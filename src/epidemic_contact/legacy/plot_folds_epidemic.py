# Overlay fold results on the epidemic curve.

import json

import numpy as np
import pandas as pd

from epidemic_contact.config import OUTPUT_DIR, RUNS_DIR
from epidemic_contact.data.infections import load_infections


def main() -> None:
    import matplotlib
    matplotlib.rcParams.update({
        "font.family":     "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size":       9,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "text.usetex":        False,
    })
    import matplotlib.dates as mdates
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    RESULTS = RUNS_DIR / "gnn/2020_apr5_jun5_cut900_feat_slide15/results.json"
    OUT     = OUTPUT_DIR / "report/figures/folds_epidemic.png"
    OUT.parent.mkdir(parents=True, exist_ok=True)

    infections = load_infections()
    timestamps = list(infections.values())
    dates = pd.to_datetime(timestamps, unit="s", utc=True)
    daily = (
        pd.Series(np.ones(len(dates), dtype=np.int32), index=dates)
        .resample("D").sum()
        .sort_index()
    )
    roll7 = daily.rolling(7, center=True, min_periods=1).mean()

    results = json.loads(RESULTS.read_text())
    folds = results["folds"]

    aps   = [f["metrics"]["ap"] * 100 for f in folds]
    ap_max = max(aps)

    fig, ax = plt.subplots(figsize=(13, 5.5), facecolor="white")
    ax.set_facecolor("white")

    t0 = pd.Timestamp("2020-04-01", tz="UTC")
    t1 = pd.Timestamp("2020-06-10", tz="UTC")
    mask = (daily.index >= t0) & (daily.index <= t1)
    roll_w  = roll7[mask]

    ax.plot(roll_w.index, roll_w.values,
            color="#B71C1C", lw=2.5, label="7-day rolling mean", zorder=2)

    cmap = plt.get_cmap("RdYlGn")

    for f in folds:
        fold_id   = f["fold"]
        t_start   = pd.Timestamp(f["train_until"], tz="UTC")
        t_end     = pd.Timestamp(f["test_until"],  tz="UTC")
        ap        = f["metrics"]["ap"] * 100
        n_inf     = f["infected_test"]
        color     = cmap(ap / ap_max)

        ax.axvspan(t_start, t_end, alpha=0.28, color=color, zorder=3)

        t_mid = t_start + (t_end - t_start) / 2
        y_top = ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 260
        ax.text(t_mid, y_top * 0.97,
                f"AP\n{ap:.1f}%",
                ha="center", va="top", fontsize=7.5,
                fontweight="bold", color="black", zorder=5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))

        ax.text(t_mid, y_top * 0.02,
                f"F{fold_id}\n(n={n_inf})",
                ha="center", va="bottom", fontsize=6.5,
                color="#444444", zorder=5)

    ax.axvline(pd.Timestamp("2020-04-05", tz="UTC"),
               color="#333333", lw=1.0, ls="--", alpha=0.5, zorder=4)

    ax.set_xlim(t0, t1)
    ax.set_xlabel("Date", labelpad=6)
    ax.set_ylabel("New diagnoses per day")
    ax.set_title(
        "Average precision by fold and epidemic curve\n"
        "GCN with TDLG and 11 handcrafted features, sliding windows of 15 and 7 days",
        fontsize=10, fontweight="bold"
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    ax.grid(True, alpha=0.25, axis="y")
    fig.autofmt_xdate(rotation=30, ha="right")

    legend_handles = [
        Line2D([0], [0], color="#B71C1C", lw=2.5, label="7-day rolling mean"),
        mpatches.Patch(color=cmap(1.0), alpha=0.5, label="Test window (high AP)"),
        mpatches.Patch(color=cmap(0.0), alpha=0.5, label="Test window (low AP)"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8,
              framealpha=0.9, edgecolor="#cccccc")

    plt.tight_layout()
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"✓ {OUT}")


if __name__ == "__main__":
    main()
