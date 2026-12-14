# Explore diagnoses, contact activity, degrees and hourly patterns.

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from epidemic_contact.config import RUNS_DIR
from epidemic_contact.config_loader import apply_yaml_defaults, load_yaml, save_run_config
from epidemic_contact.data.contacts import load_all_contacts
from epidemic_contact.data.infections import load_infections

EXPLORE_DIR = RUNS_DIR / "explore"


def get_run_dir(experiment: str) -> Path:
    run_dir = EXPLORE_DIR / experiment
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def plot_epidemic_curve(
    infections: dict,
    date_start: str | None,
    date_end: str | None,
    run_dir: Path,
) -> None:
    timestamps = list(infections.values())
    dates = pd.to_datetime(timestamps, unit="s", utc=True)
    daily = (
        pd.Series(np.ones(len(dates), dtype=np.int32), index=dates)
        .resample("D").sum()
        .sort_index()
    )
    roll7 = daily.rolling(7, center=True, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(daily.index, daily.values, color="#E53935", alpha=0.55,
           width=pd.Timedelta("20h"), label="New cases per day")
    ax.plot(roll7.index, roll7.values, color="#B71C1C", lw=2.5,
            label="7-day rolling mean")

    if date_start or date_end:
        ts0 = pd.Timestamp(date_start, tz="UTC") if date_start else daily.index[0]
        ts1 = (pd.Timestamp(date_end, tz="UTC") + pd.Timedelta(days=1)) if date_end else daily.index[-1]
        ax.axvspan(ts0, ts1, alpha=0.12, color="#1565C0", label="Analysis window")

    ax.set_xlabel("Date")
    ax.set_ylabel("New diagnoses")
    ax.set_title("Epidemic curve — COVID contact tracing (Peru)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(run_dir / "epidemic_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ epidemic_curve.png")


def plot_contact_activity(df: pd.DataFrame, run_dir: Path) -> None:
    times = pd.to_datetime(df["o_s"].values, unit="s", utc=True)
    daily = (
        pd.Series(np.ones(len(times), dtype=np.int32), index=times)
        .resample("D").sum()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(daily.index, daily.values, color="#42A5F5", alpha=0.8,
           width=pd.Timedelta("18h"))
    ax.set_xlabel("Date")
    ax.set_ylabel("Number of contacts")
    ax.set_title("Daily contacts in the analysis window")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.grid(True, alpha=0.3, axis="y")
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(run_dir / "contact_activity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ contact_activity.png")


def plot_duration_distribution(
    df: pd.DataFrame, threshold: float, run_dir: Path
) -> None:
    durations = df["contact_duration_sec"].values
    durations = durations[durations > 0]

    bins = np.logspace(0, np.log10(durations.max() + 1), 80)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(durations, bins=bins, color="#7E57C2", alpha=0.75, edgecolor="none")
    ax.axvline(threshold, color="#E53935", lw=2, linestyle="--",
               label=f"Sigmoid midpoint: {int(threshold)} s = {int(threshold)//60} min")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Contact duration (seconds)")
    ax.set_ylabel("Number of contacts")
    ax.set_title("Contact duration distribution")
    pct_above = 100 * (durations > threshold).mean()
    ax.text(0.97, 0.97, f"{pct_above:.1f}% above threshold",
            ha="right", va="top", transform=ax.transAxes,
            fontsize=10, color="#E53935")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(run_dir / "duration_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ duration_distribution.png")


def plot_degree_distribution(degrees: pd.Series, run_dir: Path) -> None:
    counter = Counter(degrees.values)
    ks     = np.array(sorted(counter.keys()))
    counts = np.array([counter[k] for k in ks])

    med = int(np.median(degrees.values))
    p95 = int(np.percentile(degrees.values, 95))

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(ks, counts, s=8, alpha=0.5, color="#1565C0")
    ax.axvline(med, color="#E53935", lw=1.5, linestyle="--",
               label=f"Median = {med}")
    ax.axvline(p95, color="#FF6F00", lw=1.5, linestyle=":",
               label=f"P95 = {p95}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Degree (distinct neighbors)")
    ax.set_ylabel("Number of users")
    ax.set_title("Degree distribution (log-log)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(run_dir / "degree_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ degree_distribution.png")


def plot_degree_by_status(
    degrees: pd.Series, infected_set: set, run_dir: Path
) -> None:
    infected_mask = degrees.index.isin(infected_set)
    deg_infected  = np.log10(degrees[infected_mask].values + 1)
    deg_healthy   = np.log10(degrees[~infected_mask].values + 1)

    fig, ax = plt.subplots(figsize=(7, 6))
    parts = ax.violinplot(
        [deg_healthy, deg_infected],
        positions=[1, 2],
        showmedians=True,
        showextrema=True,
        widths=0.6,
    )
    for pc, color in zip(parts["bodies"], ["#42A5F5", "#E53935"]):
        pc.set_facecolor(color)
        pc.set_alpha(0.7)
    parts["cmedians"].set_color("black")
    parts["cmedians"].set_linewidth(2)

    ax.set_xticks([1, 2])
    ax.set_xticklabels([
        f"No recorded diagnosis\n(n={len(deg_healthy):,})",
        f"Diagnosed\n(n={len(deg_infected):,})",
    ])
    ax.set_ylabel("log₁₀(degree + 1)")
    ax.set_title("Degree distribution by diagnosis status")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(run_dir / "degree_by_status.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ degree_by_status.png")


def plot_hourly_heatmap(df: pd.DataFrame, run_dir: Path) -> None:
    times = pd.to_datetime(df["o_s"].values, unit="s", utc=True)
    hours = times.hour.to_numpy(dtype=np.int32)
    dows  = times.dayofweek.to_numpy(dtype=np.int32)

    matrix = np.zeros((7, 24), dtype=np.int64)
    np.add.at(matrix, (dows, hours), 1)

    day_counts = np.bincount(dows, minlength=7).clip(min=1)
    matrix_avg = matrix / day_counts[:, None]

    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    fig, ax = plt.subplots(figsize=(13, 5))
    im = ax.imshow(matrix_avg, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    plt.colorbar(im, ax=ax, label="Mean hourly contacts by weekday")
    ax.set_xlabel("Hour (UTC)")
    ax.set_ylabel("Day of the week")
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}h" for h in range(24)], fontsize=8)
    ax.set_yticks(range(7))
    ax.set_yticklabels(days)
    ax.set_title("Average contacts by hour and weekday")
    plt.tight_layout()
    plt.savefig(run_dir / "hourly_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("✓ hourly_heatmap.png")


def save_summary(
    df: pd.DataFrame,
    infections: dict,
    degrees: pd.Series,
    infected_set: set,
    run_dir: Path,
    date_start: str | None,
    date_end: str | None,
    threshold: float,
) -> None:
    n_nodes         = degrees.shape[0]
    infected_in_win = int(degrees.index.isin(infected_set).sum())
    pct_above_thr   = round(100 * float((df["contact_duration_sec"].values > threshold).mean()), 2)

    summary = {
        "date_start":  date_start,
        "date_end":    date_end,
        "generated":   datetime.now().strftime("%Y-%m-%d %H:%M"),
        "contacts": {
            "total":                 int(len(df)),
            "unique_persons":        int(n_nodes),
            "median_duration_s":     float(round(df["contact_duration_sec"].median(), 1)),
            "above_threshold_count": int((df["contact_duration_sec"].values > threshold).sum()),
            "above_threshold_pct":   pct_above_thr,
            "median_degree":         float(round(degrees.median(), 1)),
            "max_degree":            int(degrees.max()),
        },
        "infections": {
            "total_dataset":  int(len(infections)),
            "in_window":      infected_in_win,
            "rate_pct":       round(100 * infected_in_win / max(n_nodes, 1), 2),
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("✓ summary.json")


def parse_args():
    p = argparse.ArgumentParser(
        description="Explore the contact and diagnosis data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
  uv run python -m epidemic_contact.explore.data_viz --config configs/explore/april_2020.yaml
  uv run python -m epidemic_contact.explore.data_viz --experiment april_2020 \\
      --date-start 2020-04-05 --date-end 2020-04-20
""",
    )
    p.add_argument("--config",            type=str,   default=None, metavar="YAML")
    p.add_argument("--experiment",        type=str,   default=None, metavar="NAME")
    p.add_argument("--date-start",        type=str,   default=None, metavar="YYYY-MM-DD")
    p.add_argument("--date-end",          type=str,   default=None, metavar="YYYY-MM-DD")
    p.add_argument("--sigmoid-threshold", type=float, default=900.0,
                   help="Sigmoid midpoint on the duration plot (default: 900 s)")

    pre, _ = p.parse_known_args()
    if pre.config:
        apply_yaml_defaults(p, pre.config)
    return p.parse_args()


def main():
    args = parse_args()

    if not args.experiment:
        raise ValueError(
            "An experiment name is required.\n"
            "  Config: --config configs/explore/april_2020.yaml\n"
            "  CLI:    --experiment april_2020 --date-start ... --date-end ..."
        )

    cfg     = load_yaml(args.config) if args.config else {}
    run_dir = get_run_dir(args.experiment)

    print(f"\n{'='*60}")
    print(f"Data exploration — {args.experiment}")
    print(f"Results → {run_dir}")
    print(f"{'='*60}")

    print("\n→ Loading the complete diagnosis registry ...")
    infections = load_infections()

    print(f"\n→ Loading contacts ({args.date_start} → {args.date_end}) ...")
    df = load_all_contacts(args.date_start, args.date_end)

    all_ids      = pd.concat([df["src_device_id"], df["dst_device_id"]])
    degrees      = all_ids.value_counts()
    infected_set = set(infections.keys())

    print(f"  Unique users: {len(degrees):,}")
    print(f"  Users diagnosed within this window: "
          f"{int(degrees.index.isin(infected_set).sum()):,}")

    save_run_config(cfg, run_dir)

    print("\n→ Generating figures ...")
    plot_epidemic_curve(infections, args.date_start, args.date_end, run_dir)
    plot_contact_activity(df, run_dir)
    plot_duration_distribution(df, args.sigmoid_threshold, run_dir)
    plot_degree_distribution(degrees, run_dir)
    plot_degree_by_status(degrees, infected_set, run_dir)
    plot_hourly_heatmap(df, run_dir)
    save_summary(df, infections, degrees, infected_set, run_dir,
                 args.date_start, args.date_end, args.sigmoid_threshold)

    print(f"\n{'='*60}")
    print(f"✓ Done — {run_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
