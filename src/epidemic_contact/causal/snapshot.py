# Build one causal snapshot per cutoff T (P0).
#
# Snapshot construction enforces these constraints.
#   - Exclude contacts at or after T.
#   - Exclude users with a known diagnosis at T from the prediction cohort.
#   - Count exposure only when a neighbor's diagnosis was known at contact
#     time and therefore known at T.
#   - Store each user's diagnosis time. Training applies the prediction
#     horizon H when it derives the labels.
#
# Usage
#   uv run python -m epidemic_contact.causal.snapshot --d-min 900
#   uv run python -m epidemic_contact.causal.snapshot --d-min 900 300 --bc-samples 500

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from epidemic_contact.causal.protocol import CUTOFFS, load_contacts_window, load_diagnoses, ts
from epidemic_contact.causal.results import read_result
from epidemic_contact.causal.spec import OBS_DAYS, TDLG_DEFAULTS, snapshot_path
from epidemic_contact.data.contacts import sigmoid_weights

FEATURE_NAMES_11 = (
    "degree",
    "n_contacts",
    "total_duration",
    "days_since_first_contact",
    "max_duration",
    "n_distinct_days",
    "contact_regularity",
    "contact_cv",
    "betweenness",
    "causal_exposure",
    "diagnosed_neighbor_rate",
)

# Six-feature subset used by the earlier G1 and G4 configurations.
FEATURE_IDX_6 = (0, 1, 2, 3, 8, 9)


def snapshot_dir(d_min: float, obs_days: int, T: float) -> Path:
    return snapshot_path(d_min, obs_days, ts(T))


def _aggregate_pairs(src: np.ndarray, dst: np.ndarray, dur: np.ndarray,
                     w: np.ndarray, n_users: int) -> tuple[np.ndarray, np.ndarray]:
    lo  = np.minimum(src, dst).astype(np.int64)
    hi  = np.maximum(src, dst).astype(np.int64)
    key = lo * np.int64(n_users) + hi

    order   = np.argsort(key, kind="stable")
    key_s   = key[order]
    bounds  = np.flatnonzero(np.r_[True, key_s[1:] != key_s[:-1]])
    uniq    = key_s[bounds]

    n_c   = np.diff(np.r_[bounds, len(key_s)]).astype(np.float32)
    tot_d = np.add.reduceat(dur[order], bounds).astype(np.float32)
    max_w = np.maximum.reduceat(w[order], bounds).astype(np.float32)

    edge_index = np.stack([uniq // np.int64(n_users), uniq % np.int64(n_users)]).astype(np.int64)
    edge_attr  = np.column_stack([n_c, tot_d, max_w]).astype(np.float32)
    return edge_index, edge_attr


def _betweenness(edge_index: np.ndarray, n_users: int, n_samples: int) -> np.ndarray:
    if n_samples == 0:
        return np.zeros(n_users, dtype=np.float32)
    try:
        import networkit as nk
    except ImportError:
        print("⚠  NetworKit unavailable. Setting betweenness to zero.")
        return np.zeros(n_users, dtype=np.float32)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".edges", delete=False) as f:
        fname = f.name
        pd.DataFrame({"src": edge_index[0], "dst": edge_index[1]}).to_csv(
            f, sep="\t", header=False, index=False
        )
    g = nk.readGraph(fname, nk.Format.EdgeListTabZero, directed=False)
    Path(fname).unlink()

    btwn = nk.centrality.EstimateBetweenness(
        g, nSamples=min(n_samples, g.numberOfNodes()), normalized=True, parallel=True
    )
    btwn.run()
    scores = np.asarray(btwn.scores(), dtype=np.float32)
    if len(scores) < n_users:
        full = np.zeros(n_users, dtype=np.float32)
        full[:len(scores)] = scores
        scores = full
    return scores[:n_users]


def build_snapshot(
    df: pd.DataFrame,
    T: float,
    diag: dict[str, float],
    d_min: float,
    obs_days: int,
    bc_samples: int,
) -> dict:
    t0_wall = time.perf_counter()
    t_start = T - obs_days * 86400.0

    win = df[(df["o_s"] >= t_start) & (df["o_s"] < T)]
    if d_min > 0:
        win = win[win["contact_duration_sec"] >= d_min]
    win = win.reset_index(drop=True)

    assert float(win["o_s"].max()) < T, "contact at or after the cutoff in the observation window"

    ids = pd.Index(pd.unique(pd.concat(
        [win["src_device_id"], win["dst_device_id"]], ignore_index=True
    )))
    n_users = len(ids)
    src = ids.get_indexer(win["src_device_id"]).astype(np.int64)
    dst = ids.get_indexer(win["dst_device_id"]).astype(np.int64)

    times = win["o_s"].to_numpy(dtype=np.float64)
    dur   = win["contact_duration_sec"].to_numpy(dtype=np.float64)
    w     = sigmoid_weights(dur, TDLG_DEFAULTS["sigmoid_threshold"],
                            TDLG_DEFAULTS["sigmoid_scale"])

    users_str = np.asarray(ids.astype(str).to_numpy(), dtype="U32")
    diag_ts   = np.array([diag.get(u, np.inf) for u in users_str], dtype=np.float64)
    eligible  = ~(diag_ts <= T)

    print(f"    contacts={len(win):,}  users={n_users:,}  "
          f"already diagnosed={int((~eligible).sum()):,}", flush=True)

    edge_index, edge_attr = _aggregate_pairs(src, dst, dur, w, n_users)

    # Compute all handcrafted features from [T-obs, T) only.
    n_contacts = (np.bincount(src, minlength=n_users)
                  + np.bincount(dst, minlength=n_users)).astype(np.float64)
    total_dur  = (np.bincount(src, weights=dur, minlength=n_users)
                  + np.bincount(dst, weights=dur, minlength=n_users))
    degree     = (np.bincount(edge_index[0], minlength=n_users)
                  + np.bincount(edge_index[1], minlength=n_users)).astype(np.float64)

    t_first = np.full(n_users, np.inf, dtype=np.float64)
    np.minimum.at(t_first, src, times)
    np.minimum.at(t_first, dst, times)
    t_first[~np.isfinite(t_first)] = t_start
    days_since_first = (T - t_first) / 86400.0     # relative to T for comparability across snapshots

    max_dur = np.zeros(n_users, dtype=np.float64)
    np.maximum.at(max_dur, src, dur)
    np.maximum.at(max_dur, dst, dur)

    days = (times // 86400).astype(np.int64)
    dd   = pd.DataFrame({"node": np.r_[src, dst], "day": np.r_[days, days]}).drop_duplicates()
    n_distinct_days = (dd.groupby("node")["day"].size()
                       .reindex(range(n_users), fill_value=0).to_numpy(dtype=np.float64))

    tt = pd.DataFrame({"node": np.r_[src, dst], "t": np.r_[times, times]})
    regularity = (tt.groupby("node")["t"].std()
                  .reindex(range(n_users)).fillna(0.0).to_numpy(dtype=np.float64))

    sum_sq = (np.bincount(src, weights=dur ** 2, minlength=n_users)
              + np.bincount(dst, weights=dur ** 2, minlength=n_users))
    mean_d = total_dur / np.maximum(n_contacts, 1)
    std_d  = np.sqrt(np.maximum(sum_sq / np.maximum(n_contacts, 1) - mean_d ** 2, 0.0))
    contact_cv = std_d / (mean_d + 1e-8)

    bc = _betweenness(edge_index, n_users, bc_samples)

    # Exposure requires the other endpoint to have a known diagnosis at contact time.
    # Every contact precedes T, so these diagnoses are also known at T.
    d_src = diag_ts[src]
    d_dst = diag_ts[dst]
    ev_src = (d_src <= times).astype(np.float64)   # A previously diagnosed source exposes the destination.
    ev_dst = (d_dst <= times).astype(np.float64)
    exposure = (np.bincount(dst, weights=ev_src, minlength=n_users)
                + np.bincount(src, weights=ev_dst, minlength=n_users))
    diagnosed_nb_rate = exposure / np.maximum(degree, 1)

    assert float(np.max(np.where(np.isfinite(d_src) & (ev_src > 0), d_src, -np.inf),
                        initial=-np.inf)) < T, "features used a diagnosis at or after T"

    feats = np.column_stack([
        degree, n_contacts, total_dur, days_since_first, max_dur,
        n_distinct_days, regularity, contact_cv, bc, exposure, diagnosed_nb_rate,
    ]).astype(np.float32)

    return {
        "T":            T,
        "t_start":      t_start,
        "d_min":        d_min,
        "obs_days":     obs_days,
        "users":        users_str,
        "diag_ts":      diag_ts,
        "eligible":     eligible,
        "feats_raw":    feats,
        "edge_index":   edge_index.astype(np.int32),
        "edge_attr":    edge_attr,
        "src":          src.astype(np.int32),
        "dst":          dst.astype(np.int32),
        "times":        times,
        "weights":      w,
        "n_contacts_win": len(win),
        "build_seconds": time.perf_counter() - t0_wall,
    }


def save_snapshot(snap: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "snapshot.npz.tmp"
    # Pass a file handle so np.savez_compressed writes to the exact temporary
    # path instead of appending another ".npz" suffix.
    with open(tmp, "wb") as fh:
        np.savez_compressed(
            fh, **{k: v for k, v in snap.items() if isinstance(v, np.ndarray)},
        )
    tmp.replace(out_dir / "snapshot.npz")
    meta = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in snap.items() if not isinstance(v, np.ndarray)}
    meta.update({
        "T_date":       ts(snap["T"]),
        "t_start_date": ts(snap["t_start"]),
        "n_users":      int(len(snap["users"])),
        "n_eligible":   int(snap["eligible"].sum()),
        "n_pairs":      int(snap["edge_index"].shape[1]),
        "feature_names": list(FEATURE_NAMES_11),
    })
    tmp = out_dir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(out_dir / "meta.json")


def load_snapshot(d_min: float, obs_days: int, T: float) -> dict:
    path = snapshot_dir(d_min, obs_days, T) / "snapshot.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing snapshot: {path}\n"
            f"  uv run python -m epidemic_contact.causal.snapshot --d-min {int(d_min)}"
        )
    z = np.load(path, allow_pickle=False)
    snap = {k: z[k] for k in z.files}
    meta = read_result(path.parent / "meta.json")
    snap.update({k: meta[k] for k in ("T", "t_start", "d_min", "obs_days")})
    return snap


def labels_at(snap: dict, horizon_days: int) -> np.ndarray:
    """Return 1 for eligible users diagnosed in (T, T+H] and 0 otherwise."""
    T = float(snap["T"])
    d = snap["diag_ts"]
    return (snap["eligible"] & (d > T) & (d <= T + horizon_days * 86400.0)).astype(np.int64)


def parse_args():
    p = argparse.ArgumentParser(description="Build causal snapshots (P0)")
    p.add_argument("--d-min",      type=float, nargs="+", default=[900.0])
    p.add_argument("--obs-days",   type=int,   default=OBS_DAYS)
    p.add_argument("--bc-samples", type=int,   default=500)
    p.add_argument("--cutoffs",    type=str,   nargs="*", default=None,
                   help="Subset of cutoff dates (default: all)")
    p.add_argument("--force",      action="store_true",
                   help="Rebuild snapshots even if they already exist")
    return p.parse_args()


def main():
    args = parse_args()
    from epidemic_contact.causal.protocol import to_ts
    cutoffs = [to_ts(d) for d in args.cutoffs] if args.cutoffs else list(CUTOFFS)

    diag = load_diagnoses()
    df   = load_contacts_window()

    for d_min in args.d_min:
        print(f"\n{'='*72}\nSnapshots — d_min={d_min:.0f}s  obs={args.obs_days}d\n{'='*72}")
        for T in cutoffs:
            out_dir = snapshot_dir(d_min, args.obs_days, T)
            if (out_dir / "snapshot.npz").exists() and not args.force:
                print(f"  T={ts(T)}  ✓ already present, skipping")
                continue
            print(f"  T={ts(T)} ...", flush=True)
            snap = build_snapshot(df, T, diag, d_min, args.obs_days, args.bc_samples)
            save_snapshot(snap, out_dir)
            print(f"    ✓ {out_dir}  ({snap['build_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
