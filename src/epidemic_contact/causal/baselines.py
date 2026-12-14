# Contact tracing baseline using information available at cutoff T (P2).
#
#   S_u(T) = Σ_{(u,v,t) ∈ [T-15d, T)} w_dur(u,v,t) · exp(-(T-t)/τ) · 1[diag(v) ≤ T]
#
# Select τ on the validation snapshot and apply it unchanged to the test snapshot.
# Compute two simpler alternatives alongside this score.
#   n_diag_neighbors  counts distinct neighbors with a known diagnosis at T.
#   dur_with_diag     sums the time spent with those neighbors.
#
# This score uses all diagnoses known at the cutoff, including diagnoses
# recorded after a contact. The GNN feature causal_exposure requires
# diag(v) ≤ t_contact. Both rules respect T, but the baseline can use
# more information and provides a stronger comparison.
#
# Usage
#   uv run python -m epidemic_contact.causal.baselines --horizon 7

import argparse
import json

import numpy as np

from epidemic_contact.causal.checks import assert_all, snapshot_checks
from epidemic_contact.causal.metrics import best_threshold, compute_metrics, topk_table
from epidemic_contact.causal.protocol import CUTOFFS
from epidemic_contact.causal.snapshot import labels_at, load_snapshot
from epidemic_contact.causal.spec import CUTOFF_DATES, FOLDS, OBS_DAYS
from epidemic_contact.config import RUNS_DIR

OUT_DIR = RUNS_DIR / "causal" / "experiments"
TAUS = (2 * 3600.0, 12 * 3600.0, 24 * 3600.0, 72 * 3600.0)
TAU_LABELS = {2 * 3600.0: "2h", 12 * 3600.0: "12h", 24 * 3600.0: "24h", 72 * 3600.0: "72h"}


def exposure_scores(snap: dict, taus: tuple[float, ...]) -> dict[str, np.ndarray]:
    T   = float(snap["T"])
    src = snap["src"].astype(np.int64)
    dst = snap["dst"].astype(np.int64)
    t   = snap["times"]
    w   = snap["weights"].astype(np.float64)
    dur = None
    n   = len(snap["users"])
    diag = snap["diag_ts"]

    known = diag <= T                       # diagnoses known at the cutoff
    k_src = known[src].astype(np.float64)   # A diagnosed source exposes the destination.
    k_dst = known[dst].astype(np.float64)

    out = {}
    for tau in taus:
        decay = np.exp(-(T - t) / tau)
        out[f"S_tau_{TAU_LABELS[tau]}"] = (
            np.bincount(dst, weights=w * decay * k_src, minlength=n)
            + np.bincount(src, weights=w * decay * k_dst, minlength=n)
        ).astype(np.float32)

    # Count distinct diagnosed neighbors on the aggregated graph.
    ei_s, ei_d = snap["edge_index"][0].astype(np.int64), snap["edge_index"][1].astype(np.int64)
    out["n_diag_neighbors"] = (
        np.bincount(ei_d, weights=known[ei_s].astype(np.float64), minlength=n)
        + np.bincount(ei_s, weights=known[ei_d].astype(np.float64), minlength=n)
    ).astype(np.float32)

    # Sum contact time with diagnosed neighbors.
    dur = snap["edge_attr"][:, 1].astype(np.float64)   # total_duration per pair
    out["dur_with_diag"] = (
        np.bincount(ei_d, weights=dur * known[ei_s], minlength=n)
        + np.bincount(ei_s, weights=dur * known[ei_d], minlength=n)
    ).astype(np.float32)

    return out


def run_fold(fold_idx: int, horizon: int, d_min: float, obs_days: int,
             taus: tuple[float, ...]) -> dict:
    i_tr, i_va, i_te = FOLDS[fold_idx]
    snap_va = load_snapshot(d_min, obs_days, CUTOFFS[i_va])
    snap_te = load_snapshot(d_min, obs_days, CUTOFFS[i_te])

    checks = (snapshot_checks(snap_va, horizon, "val")
              + snapshot_checks(snap_te, horizon, "test"))
    assert_all(checks, f"P2 fold{fold_idx+1}")

    e_va, e_te = snap_va["eligible"], snap_te["eligible"]
    y_va = labels_at(snap_va, horizon)[e_va]
    y_te = labels_at(snap_te, horizon)[e_te]

    S_va = exposure_scores(snap_va, taus)
    S_te = exposure_scores(snap_te, taus)

    # Select τ using validation data only.
    tau_keys = [f"S_tau_{TAU_LABELS[t]}" for t in taus]
    val_ap = {k: compute_metrics(y_va, S_va[k][e_va], 0.5)["ap"] for k in tau_keys}
    best_tau = max(tau_keys, key=lambda k: (val_ap[k] if not np.isnan(val_ap[k]) else -1))

    results = {}
    for name in tau_keys + ["n_diag_neighbors", "dur_with_diag"]:
        s_va, s_te = S_va[name][e_va], S_te[name][e_te]
        thr = best_threshold(y_va, s_va)
        results[name] = {
            "metrics_val":  compute_metrics(y_va, s_va, thr),
            "metrics_test": compute_metrics(y_te, s_te, thr),
            "topk_test":    topk_table(y_te, s_te),
        }

    return {
        "fold":         fold_idx + 1,
        "horizon":      horizon,
        "d_min":        d_min,
        "cutoffs":      {"val": CUTOFF_DATES[i_va], "test": CUTOFF_DATES[i_te]},
        "tau_selection": {"val_ap": val_ap, "selected_tau": best_tau},
        "scores":       results,
        "best":         results[best_tau],
        "checks":       checks,
        "preds": {
            "y_true": y_te,
            "y_score": S_te[best_tau][e_te],
            "y_true_val": y_va,
            "y_score_val": S_va[best_tau][e_va],
        },
    }


def parse_args():
    p = argparse.ArgumentParser(description="Compute a causal exposure baseline without training a model (P2)")
    p.add_argument("--horizon",  type=int,   default=7)
    p.add_argument("--d-min",    type=float, default=900.0)
    p.add_argument("--obs-days", type=int,   default=OBS_DAYS)
    p.add_argument("--folds",    type=int,   nargs="+", choices=range(1, len(FOLDS) + 1), default=None)
    return p.parse_args()


def main():
    args  = parse_args()
    folds = [f - 1 for f in args.folds] if args.folds else list(range(len(FOLDS)))
    key   = f"P2_exposure_H{args.horizon}_dmin{int(args.d_min)}"

    print(f"\n{'='*72}\nCausal exposure baseline (P2) — {key}\n{'='*72}")

    for f in folds:
        res = run_fold(f, args.horizon, args.d_min, args.obs_days, TAUS)
        out = OUT_DIR / key / f"fold{f+1}"
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "preds.npz", **res.pop("preds"))
        (out / "metrics.json").write_text(json.dumps(res, indent=2, default=str))

        m = res["best"]["metrics_test"]
        print(f"  fold{f+1}  τ*={res['tau_selection']['selected_tau']:<14} "
              f"AP={100*m['ap']:.3f}%  AUC={100*m['auc']:.1f}%  "
              f"lift={m['lift_ap']:.1f}×  pos={m['n_positives']}")
        for name in ("n_diag_neighbors", "dur_with_diag"):
            mm = res["scores"][name]["metrics_test"]
            print(f"           {name:<18} AP={100*mm['ap']:.3f}%  "
                  f"AUC={100*mm['auc']:.1f}%  lift={mm['lift_ap']:.1f}×")


if __name__ == "__main__":
    main()
