# Restrict the evaluation to users with at least one neighbor whose diagnosis
# is known at T. Contact tracing has an observable signal in this subgroup.
#
# In the study data, 96–99.5% of eligible users had no diagnosed neighbor.
# Their exposure scores are all zero, so tracing cannot rank them.
# Including these ties dilutes the aggregate metrics.
#
# Reuse predictions saved in preds.npz and restrict the evaluation cohort.
# Keep the original scores and decision thresholds.
# No training or threshold selection is required.
#
# Run with uv run python -m epidemic_contact.causal.subpop

import collections
import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from epidemic_contact.causal.protocol import CUTOFFS
from epidemic_contact.causal.snapshot import snapshot_dir
from epidemic_contact.causal.spec import CUTOFF_DATES, FOLDS, OBS_DAYS
from epidemic_contact.config import RUNS_DIR

EXP = RUNS_DIR / "causal" / "experiments"
IDX_EXPOSURE = 9        # causal_exposure
IDX_DIAG_RATE = 10      # diagnosed_neighbor_rate

LBL = {"B0": "Random ranking", "B1": "LogReg 11 features", "B2": "LightGBM 11 features",
       "G1": "GCN 6 features", "G2": "GCN 11 features", "G3": "GCN TDLG only",
       "G4": "GCN TDLG+6 features", "G5": "GCN TDLG+11 features", "G6": "GCN shuffled TDLG+11",
       "G7": "GraphSAGE full", "G8": "GATv2 full"}


def test_cutoff(fold: int) -> float:
    """Fold directories start at 1. The FOLDS array starts at 0."""
    return CUTOFFS[FOLDS[fold - 1][2]]


def masks_for(fold: int) -> dict:
    T = test_cutoff(fold)
    snap = np.load(snapshot_dir(900.0, OBS_DAYS, T) / "snapshot.npz")
    feats = snap["feats_raw"][snap["eligible"].astype(bool)]
    return {
        "diagnosed_neighbor": feats[:, IDX_DIAG_RATE] > 0,
        "nonzero_exposure": feats[:, IDX_EXPOSURE] > 0,
    }


def metrics(y, s) -> dict | None:
    if y.sum() < 5 or len(np.unique(s)) < 2:
        return None
    prev = float(y.mean())
    ap = float(average_precision_score(y, s))
    return {"n": int(len(y)), "n_pos": int(y.sum()), "prevalence": prev,
            "ap": ap, "auc": float(roc_auc_score(y, s)), "lift": ap / prev}


def main():
    # 1. Size and prevalence of each subgroup by fold.
    print("=" * 96)
    print("Subgroups — eligible users at each test cutoff")
    print("=" * 96)
    print(f"  {'fold':<6}{'test T':<12}{'eligible':>11}{'pos':>6}{'prev':>8}"
          f"{'| diagnosed neighbor':>21}{'pos':>6}{'prev':>9}{'x prev':>8}")
    subpop_info = {}
    for fold in range(1, len(FOLDS) + 1):
        m = masks_for(fold)["diagnosed_neighbor"]
        p = np.load(EXP / "G5_H7_dmin900_sig7200_k16_full_deg500" / f"fold{fold}" / "seed0" / "preds.npz")
        y = p["y_true"]
        subpop_info[fold] = m
        pr_all, pr_sub = y.mean(), y[m].mean() if m.sum() else 0.0
        print(f"  {fold:<6}{CUTOFF_DATES[FOLDS[fold-1][2]]:<12}{len(y):>11,}{int(y.sum()):>6}"
              f"{100*pr_all:>7.3f}%{m.sum():>16,} ({100*m.mean():.1f}%){int(y[m].sum()):>6}"
              f"{100*pr_sub:>8.3f}%{pr_sub/pr_all:>7.1f}x")

    # 2. Relative risk. Is a user with a diagnosed neighbor more likely
    #    to receive a future diagnosis?
    print()
    print("=" * 96)
    print("Pooled relative risk of diagnosis within seven days by diagnosed neighbor status at T")
    print("=" * 96)
    a = b = c = d = 0   # contingency table for diagnosed neighbor and positive outcome
    for fold in range(1, len(FOLDS) + 1):
        m = subpop_info[fold]
        y = np.load(EXP / "G5_H7_dmin900_sig7200_k16_full_deg500" / f"fold{fold}" / "seed0" / "preds.npz")["y_true"].astype(bool)
        a += int((m & y).sum());  b += int((m & ~y).sum())
        c += int((~m & y).sum()); d += int((~m & ~y).sum())
    r1, r0 = a / max(a + b, 1), c / max(c + d, 1)
    rr = r1 / r0 if r0 else float("nan")
    # Katz log-normal 95% confidence interval
    se = np.sqrt(1/max(a,1) - 1/max(a+b,1) + 1/max(c,1) - 1/max(c+d,1))
    lo, hi = rr * np.exp(-1.96 * se), rr * np.exp(1.96 * se)
    print(f"  at least one diagnosed neighbor: {a:>6} positives / {a+b:>9,}  -> {100*r1:.4f}%")
    print(f"  no diagnosed neighbors:          {c:>6} positives / {c+d:>9,}  -> {100*r0:.4f}%")
    print(f"\n  relative risk = {rr:.2f}   95% CI [{lo:.2f}, {hi:.2f}]"
          f"   ({'interval includes 1' if lo <= 1 <= hi else 'interval excludes 1'})")
    print(f"  positives in the subgroup: {a} out of {a+c}"
          f"  ({100*a/max(a+c,1):.1f}% of cases potentially reachable by tracing)")

    # 3. Pool model performance across the five folds to increase positive counts.
    for mask_name in ("diagnosed_neighbor",):
        print()
        print("=" * 96)
        print(f"Performance within subgroup — {mask_name}")
        print("=" * 96)
        # Pool the five folds separately for each seed. Each individual fold
        # contains only two to eight positive cases in this subgroup.
        # Convert scores to ranks within each fold before pooling because
        # logit scales may vary across folds.
        pooled = collections.defaultdict(lambda: collections.defaultdict(list))
        for d in sorted(EXP.glob("*/fold*/seed*/preds.npz")):
            spec = d.parts[-4]
            name = spec.split("_")[0]
            if name not in LBL or "_H7_" not in spec:
                continue
            fold = int(d.parts[-3].replace("fold", ""))
            seed = int(d.parts[-2].replace("seed", ""))
            m = masks_for(fold)[mask_name]
            p = np.load(d)
            ys, ss = p["y_true"][m], p["y_score"][m].astype(np.float64)
            rk = ss.argsort().argsort() / max(len(ss) - 1, 1)
            pooled[name][seed].append((ys, rk))
        agg = collections.defaultdict(list)
        for name, per_seed in pooled.items():
            for seed, parts in per_seed.items():
                y = np.concatenate([x[0] for x in parts])
                s_ = np.concatenate([x[1] for x in parts])
                r = metrics(y, s_)
                if r:
                    agg[name].append(r)

        print(f"  {'':<4}{'model':<24}{'AUC':>9}{'std dev':>9}{'AP':>9}"
              f"{'prevalence':>12}{'lift':>8}{'runs':>6}")
        rows = []
        for n, v in agg.items():
            auc = np.array([x["auc"] for x in v])
            ap = np.array([x["ap"] for x in v])
            li = np.array([x["lift"] for x in v])
            pv = np.array([x["prevalence"] for x in v])
            rows.append((auc.mean(), n, auc, ap, li, pv, len(v)))
        for auc, n, a, ap, li, pv, k in sorted(rows, reverse=True):
            print(f"  {n:<4}{LBL[n]:<24}{100*auc:>8.2f}%{100*a.std():>8.2f}%"
                  f"{100*ap.mean():>8.3f}%{100*pv.mean():>11.3f}%{li.mean():>7.2f}x{k:>6}")

        out = RUNS_DIR / "causal" / f"subpop_{mask_name}.json"
        out.write_text(json.dumps(
            {n: {"mean_auc": float(np.mean([x["auc"] for x in v])),
                 "mean_ap": float(np.mean([x["ap"] for x in v])),
                 "mean_lift": float(np.mean([x["lift"] for x in v])),
                 "runs": v} for n, v in agg.items()}, indent=2))
        print(f"\n  -> {out}")


if __name__ == "__main__":
    main()
