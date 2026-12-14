# Check cohort sizes and contact counts before training (P0/P3/P8).
#
# Answer three questions without fitting models.
#   1. P0 — How many positives are there at horizons of 3, 7, 14 and 30 days?
#   2. P3 — How does the available signal change between 7 and 14 days?
#   3. P8 — How many users reach the max_degree=500 cap?
#
# Usage
#   uv run python -m epidemic_contact.causal.diagnose
#   uv run python -m epidemic_contact.causal.diagnose --d-min 300 900 --out output/runs/causal/diagnostic.json

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from epidemic_contact.causal.protocol import CUTOFFS, load_contacts_window, load_diagnoses, ts
from epidemic_contact.causal.spec import HORIZONS_DIAG, OBS_DAYS
from epidemic_contact.config import RUNS_DIR

OUT_DEFAULT = RUNS_DIR / "causal" / "diagnostic.json"


def degree_stats(codes_src: np.ndarray, codes_dst: np.ndarray, n_users: int,
                 caps: tuple[int, ...]) -> dict:
    deg = (
        np.bincount(codes_src, minlength=n_users)
        + np.bincount(codes_dst, minlength=n_users)
    ).astype(np.int64)
    deg = deg[deg > 0]

    total_inc = int(deg.sum())
    # Upper bound on TDLG work before the six-hour filter, summed over within-user pairs.
    pairs_full = float((deg.astype(np.float64) ** 2).sum())

    out = {
        "n_active_users":     int(len(deg)),
        "degree_mean":        round(float(deg.mean()), 2),
        "degree_median":      int(np.median(deg)),
        "degree_p99":         int(np.percentile(deg, 99)),
        "degree_max":         int(deg.max()),
        "total_incidences": total_inc,
        "potential_pairs_uncapped": pairs_full,
        "caps": {},
    }
    for cap in caps:
        capped     = np.minimum(deg, cap)
        pairs_cap  = float((capped.astype(np.float64) ** 2).sum())
        n_touched  = int((deg > cap).sum())
        out["caps"][str(cap)] = {
            "n_users_above_cap":      n_touched,
            "pct_users_above_cap":    round(100 * n_touched / max(len(deg), 1), 4),
            "removed_incidences":  int((deg - capped).sum()),
            "pct_incidences_removed": round(
                100 * float((deg - capped).sum()) / max(total_inc, 1), 3
            ),
            "pct_potential_pairs_removed": round(
                100 * (1.0 - pairs_cap / max(pairs_full, 1.0)), 3
            ),
        }
    return out


def snapshot_report(df: pd.DataFrame, T: float, diag: dict[str, float],
                    d_min: float, caps: tuple[int, ...]) -> dict:
    t_start = T - OBS_DAYS * 86400.0
    win = df[(df["o_s"] >= t_start) & (df["o_s"] < T)]
    if d_min > 0:
        win = win[win["contact_duration_sec"] >= d_min]

    src = win["src_device_id"]
    dst = win["dst_device_id"]

    ids  = pd.Index(pd.unique(pd.concat([src, dst], ignore_index=True)))
    n_users = len(ids)
    codes_src = ids.get_indexer(src).astype(np.int64)
    codes_dst = ids.get_indexer(dst).astype(np.int64)

    # Separate diagnoses known at T (features) from future diagnoses (labels).
    diag_ts = ids.map(lambda k: diag.get(str(k), np.inf)).to_numpy(dtype=np.float64)

    already   = diag_ts <= T                     # exclude from the prediction cohort
    eligible  = ~already
    n_elig    = int(eligible.sum())

    rec = {
        "T":                    ts(T),
        "observation_window":  f"{ts(t_start)} → {ts(T)}",
        "d_min_s":              d_min,
        "n_contacts":           int(len(win)),
        "n_users":              n_users,
        "n_unique_pairs":     int(len(np.unique(
            np.minimum(codes_src, codes_dst) * np.int64(n_users)
            + np.maximum(codes_src, codes_dst)
        ))),
        "n_diagnosed_by_T": int(already.sum()),
        "n_eligible":          n_elig,
        "known_seeds_at_T":     int(already.sum()),
        "horizons": {},
        "degree": degree_stats(codes_src, codes_dst, n_users, caps),
    }

    for H in HORIZONS_DIAG:
        pos = eligible & (diag_ts > T) & (diag_ts <= T + H * 86400.0)
        n_pos = int(pos.sum())
        rec["horizons"][f"H{H}"] = {
            "n_positives":   n_pos,
            "prevalence_pct": round(100 * n_pos / max(n_elig, 1), 5),
            "imbalance_ratio": round((n_elig - n_pos) / max(n_pos, 1), 1),
        }
    return rec


def parse_args():
    p = argparse.ArgumentParser(
        description="Inspect cohort sizes, prediction horizons and degree caps (P0/P3/P8)",
    )
    p.add_argument("--d-min", type=float, nargs="+", default=[900.0, 300.0],
                   help="Minimum contact durations to evaluate in seconds (default: 900 300)")
    p.add_argument("--caps", type=int, nargs="+", default=[250, 500, 1000],
                   help="Degree caps to evaluate (default: 250 500 1000)")
    p.add_argument("--out", type=str, default=str(OUT_DEFAULT))
    return p.parse_args()


def main():
    args = parse_args()
    caps = tuple(args.caps)

    print(f"\n{'='*72}")
    print("Causal protocol — P0 (feasibility) / P3 (horizons) / P8 (degree cap)")
    print(f"{'='*72}\n")

    diag = load_diagnoses()
    df   = load_contacts_window()

    report = {
        "protocol": {
            "observation_days": OBS_DAYS,
            "cutoffs":           [ts(T) for T in CUTOFFS],
            "horizons_evaluated":  HORIZONS_DIAG,
            "caps_evaluated":      list(caps),
        },
        "snapshots": {},
    }

    for d_min in args.d_min:
        key = f"d_min_{int(d_min)}s"
        report["snapshots"][key] = []
        print(f"\n{'─'*72}")
        print(f"d_min = {d_min:.0f}s")
        print(f"{'─'*72}")
        for T in CUTOFFS:
            rec = snapshot_report(df, T, diag, d_min, caps)
            report["snapshots"][key].append(rec)
            h7 = rec["horizons"]["H7"]
            print(
                f"  T={rec['T']}  contacts={rec['n_contacts']:>11,}  "
                f"users={rec['n_users']:>9,}  eligible={rec['n_eligible']:>9,}  "
                f"pos@7d={h7['n_positives']:>5,}  prev={h7['prevalence_pct']:.4f}%  "
                f"ratio={h7['imbalance_ratio']:.0f}:1"
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print(f"\n{'='*72}")
    print("P3 — positives by horizon (d_min = 900 s)")
    print(f"{'='*72}")
    hdr = f"  {'T':<12}" + "".join(f"{'H'+str(H):>10}" for H in HORIZONS_DIAG)
    print(hdr)
    for rec in report["snapshots"]["d_min_900s"]:
        row = f"  {rec['T']:<12}"
        for H in HORIZONS_DIAG:
            row += f"{rec['horizons'][f'H{H}']['n_positives']:>10,}"
        print(row)

    print(f"\n{'='*72}")
    print("P8 — impact of the degree cap (d_min = 900 s)")
    print(f"{'='*72}")
    for rec in report["snapshots"]["d_min_900s"]:
        c = rec["degree"]["caps"]["500"]
        print(
            f"  T={rec['T']}  deg_max={rec['degree']['degree_max']:>7,}  "
            f"p99={rec['degree']['degree_p99']:>5,}  "
            f"users>500 = {c['n_users_above_cap']:>6,} ({c['pct_users_above_cap']:.3f}%)  "
            f"potential pairs removed = {c['pct_potential_pairs_removed']:.2f}%"
        )

    print(f"\n✓ Full report: {out}")


if __name__ == "__main__":
    main()
