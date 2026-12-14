# Summarize causal experiment results (P9/P10/P11).
#
# Read saved preds.npz files without retraining.
#   - Report AP for every fold and seed alongside the mean.
#   - Compare models with paired ΔAP and bootstrap confidence intervals.
#   - Summarize results at fixed top-k budgets.
#
# Usage
#   uv run python -m epidemic_contact.causal.report
#   uv run python -m epidemic_contact.causal.report --delta G5 G2 --delta G5 G6
#   uv run python -m epidemic_contact.causal.report --topk G5_H7_dmin900_sig7200_k16_full_deg500

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from epidemic_contact.causal.metrics import aggregate
from epidemic_contact.causal.results import read_result
from epidemic_contact.config import RUNS_DIR

EXP_DIR = RUNS_DIR / "causal" / "experiments"
SCALARS = ("ap", "auc", "f1", "precision", "recall", "mcc", "lift_ap", "prevalence")


def load_runs() -> dict[str, list[dict]]:
    runs = defaultdict(list)
    for path in sorted(EXP_DIR.glob("*/fold*/seed*/metrics.json")):
        rec = read_result(path)
        rec["_dir"] = str(path.parent)
        runs[rec["spec_key"]].append(rec)
    for path in sorted(EXP_DIR.glob("P2_*/fold*/metrics.json")):
        rec = read_result(path)
        runs[path.parent.parent.name].append({
            "spec_key": path.parent.parent.name, "fold": rec["fold"], "seed": 0,
            "metrics_test": rec["best"]["metrics_test"],
            "topk_test": rec["best"]["topk_test"],
            "_dir": str(path.parent),
        })
    return dict(runs)


def load_preds(run_dir: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(Path(run_dir) / "preds.npz")
    return z["y_true"], z["y_score"]


def summarize(runs: dict[str, list[dict]]) -> dict:
    out = {}
    for key, recs in runs.items():
        by_fold = defaultdict(list)
        for r in recs:
            by_fold[r["fold"]].append(r["metrics_test"])

        folds = {}
        for f, ms in sorted(by_fold.items()):
            folds[f] = {
                **aggregate(ms, SCALARS),
                "n_seeds":    len(ms),
                "n_positives": ms[0]["n_positives"],
                "n_eligible": ms[0]["n_eligible"],
            }
        fold_means = [{"ap": folds[f]["ap_mean"], "auc": folds[f]["auc_mean"],
                       "lift_ap": folds[f]["lift_ap_mean"], "f1": folds[f]["f1_mean"],
                       "precision": folds[f]["precision_mean"],
                       "recall": folds[f]["recall_mean"], "mcc": folds[f]["mcc_mean"],
                       "prevalence": folds[f]["prevalence_mean"]}
                      for f in sorted(folds)]
        out[key] = {"by_fold": folds,
                    "global": aggregate(fold_means, SCALARS),
                    "n_runs": len(recs)}
    return out


def paired_delta(runs: dict, key_a: str, key_b: str, n_boot: int = 2000,
                 seed: int = 0) -> dict:
    """Estimate ΔAP = AP(a) − AP(b) by fold with a paired bootstrap over users."""
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed)

    dirs_a = defaultdict(list)
    dirs_b = defaultdict(list)
    for r in runs.get(key_a, []):
        dirs_a[r["fold"]].append(r["_dir"])
    for r in runs.get(key_b, []):
        dirs_b[r["fold"]].append(r["_dir"])

    per_fold = {}
    for f in sorted(set(dirs_a) & set(dirs_b)):
        ya, sa = load_preds(dirs_a[f][0])
        yb, sb = load_preds(dirs_b[f][0])
        if len(ya) != len(yb) or not np.array_equal(ya, yb):
            per_fold[f] = {"error": "test cohorts cannot be paired"}
            continue

        # Average scores over available seeds and analyze seed variability separately.
        sa = np.mean([load_preds(d)[1] for d in dirs_a[f]], axis=0)
        sb = np.mean([load_preds(d)[1] for d in dirs_b[f]], axis=0)

        obs = float(average_precision_score(ya, sa) - average_precision_score(ya, sb))
        n   = len(ya)
        boots = np.empty(n_boot)
        for i in range(n_boot):
            idx = rng.integers(0, n, n)
            if ya[idx].sum() == 0:
                boots[i] = np.nan
                continue
            boots[i] = (average_precision_score(ya[idx], sa[idx])
                        - average_precision_score(ya[idx], sb[idx]))
        boots = boots[~np.isnan(boots)]
        per_fold[f] = {
            "delta_ap":   obs,
            "ci95":       [float(np.percentile(boots, 2.5)),
                           float(np.percentile(boots, 97.5))],
            "p_positive":  float((boots > 0).mean()),
            "n_test":     n,
            "n_positives": int(ya.sum()),
        }
    return {"a": key_a, "b": key_b, "by_fold": per_fold}


def _resolve(runs: dict, name: str) -> str:
    if name in runs:
        return name
    cand = [k for k in runs if k.split("_")[0] == name]
    if len(cand) == 1:
        return cand[0]
    raise SystemExit(f"{name!r} is ambiguous or missing. Candidates: {cand or sorted(runs)}")


def print_table(summary: dict) -> None:
    print(f"\n{'='*104}")
    print("Test AP (%) averaged over seeds per fold, then mean ± standard deviation across folds")
    print(f"{'='*104}")
    print(f"  {'spec':<48}" + "".join(f"{'F'+str(i):>10}" for i in range(1, 6))
          + f"{'mean':>12}{'lift':>8}")
    for key in sorted(summary):
        s = summary[key]
        row = f"  {key:<48}"
        for f in range(1, 6):
            if f in s["by_fold"]:
                row += f"{100*s['by_fold'][f]['ap_mean']:>10.3f}"
            else:
                row += f"{'—':>10}"
        row += f"{100*s['global']['ap_mean']:>10.3f}±{100*s['global']['ap_std']:<4.2f}"
        row += f"{s['global']['lift_ap_mean']:>7.1f}×"
        print(row)


def print_topk(runs: dict, key: str) -> None:
    recs = sorted(runs.get(key, []), key=lambda r: (r["fold"], r["seed"]))
    if not recs:
        raise SystemExit(f"no runs for {key!r}")
    print(f"\n{'='*88}")
    print(f"Performance at fixed alert budgets (P11) — {key}")
    print(f"{'='*88}")
    by_fold = defaultdict(list)
    for r in recs:
        by_fold[r["fold"]].append(r["topk_test"])
    for f in sorted(by_fold):
        print(f"\n  Fold {f} :")
        print(f"    {'budget':>8}{'alerts':>10}{'TP':>8}{'precision':>12}"
              f"{'recall':>10}{'enrichment':>13}")
        n_b = len(by_fold[f][0])
        for i in range(n_b):
            rows = [t[i] for t in by_fold[f]]
            print(f"    {rows[0]['budget_pct']:>7.1f}%{rows[0]['n_alerts']:>10,}"
                  f"{np.mean([r['true_positives'] for r in rows]):>8.1f}"
                  f"{100*np.mean([r['precision'] for r in rows]):>11.2f}%"
                  f"{100*np.mean([r['recall'] for r in rows]):>9.1f}%"
                  f"{np.mean([r['enrichment'] for r in rows]):>12.1f}×")


def parse_args():
    p = argparse.ArgumentParser(description="Summarize causal experiments")
    p.add_argument("--delta", type=str, nargs=2, action="append", default=None,
                   metavar=("A", "B"), help="Paired ΔAP for two experiments")
    p.add_argument("--topk",  type=str, default=None, help="Top-k table for one experiment")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out",   type=str, default=str(RUNS_DIR / "causal" / "summary.json"))
    return p.parse_args()


def main():
    args = parse_args()
    runs = load_runs()
    if not runs:
        raise SystemExit(f"No results found in {EXP_DIR}")

    summary = summarize(runs)
    print_table(summary)

    deltas = []
    for a, b in (args.delta or []):
        d = paired_delta(runs, _resolve(runs, a), _resolve(runs, b), args.n_boot)
        deltas.append(d)
        print(f"\n{'─'*80}\nΔAP  {d['a']}  −  {d['b']}\n{'─'*80}")
        for f, r in sorted(d["by_fold"].items()):
            if "error" in r:
                print(f"  fold {f} : {r['error']}")
                continue
            print(f"  fold {f} : ΔAP = {100*r['delta_ap']:+.3f} pp   "
                  f"95% CI [{100*r['ci95'][0]:+.3f}, {100*r['ci95'][1]:+.3f}]   "
                  f"P(Δ>0) = {r['p_positive']:.3f}   ({r['n_positives']} positives)")

    if args.topk:
        print_topk(runs, _resolve(runs, args.topk))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "deltas": deltas},
                              indent=2, default=str))
    print(f"\n✓ Summary: {out}")


if __name__ == "__main__":
    main()
