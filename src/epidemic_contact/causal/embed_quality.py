# Check spectral localization and transfer between snapshots.
#
# Two numerical issues can prevent the GNN from using the embeddings
# even when useful information is present in the contact graph.
#
#   1. Localization. Eigenvectors of the raw adjacency matrix can concentrate
#      on a few dense cliques. After standardization most users then receive
#      nearly zero feature values.
#   2. Transfer. Each snapshot has its own eigendecomposition.
#      Check correlations between consecutive snapshots after Procrustes
#      alignment. Weak correlations can prevent a model from interpreting
#      test coordinates in the basis learned during training.
#
# Run these checks before interpreting prediction results.
# Numerical artifacts can obscure a real association.
#
# Usage
#   uv run python -m epidemic_contact.causal.embed_quality
#   uv run python -m epidemic_contact.causal.embed_quality --normalize sym
#   uv run python -m epidemic_contact.causal.embed_quality --normalize none sym   # compare both modes

import argparse
import json
from pathlib import Path

import numpy as np

from epidemic_contact.causal.align import align_to_reference
from epidemic_contact.causal.protocol import CUTOFFS
from epidemic_contact.causal.spec import CUTOFF_DATES, OBS_DAYS, TDLG_DEFAULTS
from epidemic_contact.causal.tdlg import load_embeddings, tdlg_dir, tdlg_key
from epidemic_contact.config import RUNS_DIR


def localization(Z: np.ndarray) -> dict:
    mag = np.abs(Z).sum(axis=1).astype(np.float64)
    s   = np.sort(mag)[::-1]
    tot = max(s.sum(), 1e-300)
    n   = len(s)

    sd = Z.std(axis=0)
    Zs = (Z - Z.mean(axis=0)) / np.maximum(sd, 1e-12)

    return {
        "n_users":            int(n),
        "pct_nonzero":       round(100 * float((np.abs(Z) > 0).any(axis=1).mean()), 3),
        "mass_top_0.1pct":   round(100 * float(s[:max(1, n // 1000)].sum() / tot), 3),
        "mass_top_1pct":     round(100 * float(s[:max(1, n // 100)].sum() / tot), 3),
        "magnitude_p50":      float(np.percentile(mag, 50)),
        "magnitude_p100":     float(mag.max()),
        "ratio_p100_p50":     float(mag.max() / max(np.percentile(mag, 50), 1e-300)),
        "pct_abs_z_lt_0.01_after_scaling": round(100 * float((np.abs(Zs) < 0.01).mean()), 3),
        "max_abs_z_after_scaling":         round(float(np.abs(Zs).max()), 1),
    }


def transfer(Z_a: np.ndarray, u_a: np.ndarray,
              Z_b: np.ndarray, u_b: np.ndarray, seed: int = 0) -> dict:
    """Align Z_b to Z_a and measure transfer between snapshots."""
    Z_al, info = align_to_reference(Z_b, u_b, Z_a, u_a)
    common, i_b, i_a = np.intersect1d(u_b, u_a, return_indices=True)
    if len(common) < Z_a.shape[1] * 10:
        return {**info, "corr_median": None}

    A, B = Z_al[i_b], Z_a[i_a]
    rng  = np.random.default_rng(seed)
    _, info_rand = align_to_reference(Z_b[i_b][rng.permutation(len(i_b))],
                                      common, B, common)

    cor = np.array([np.corrcoef(A[:, j], B[:, j])[0, 1] for j in range(A.shape[1])])
    cor = cor[np.isfinite(cor)]
    return {
        **info,
        "random_control_residual": info_rand.get("residual_after"),
        "corr_min":     round(float(cor.min()), 4),
        "corr_median":  round(float(np.median(cor)), 4),
        "corr_max":     round(float(cor.max()), 4),
        "n_dims_corr_above_0.1": int((np.abs(cor) > 0.1).sum()),
        "n_dims":       int(len(cor)),
    }


def parse_args():
    p = argparse.ArgumentParser(description="TDLG embedding quality")
    p.add_argument("--normalize", type=str, nargs="+", default=["none"],
                   choices=["none", "sym"])
    p.add_argument("--d-min",     type=float, default=TDLG_DEFAULTS["d_min"])
    p.add_argument("--sigma",     type=float, default=TDLG_DEFAULTS["sigma_t"])
    p.add_argument("--variant",   type=str,   default="full")
    p.add_argument("--max-degree", type=int,  default=500)
    p.add_argument("--k",         type=int,   default=16)
    p.add_argument("--out", type=str, default=str(RUNS_DIR / "causal" / "embed_quality.json"))
    return p.parse_args()


def main():
    args   = parse_args()
    report = {}

    for norm in args.normalize:
        key = tdlg_key(args.d_min, OBS_DAYS, args.sigma, args.variant,
                       args.max_degree, TDLG_DEFAULTS["cutoff_sigmas"], norm)
        avail = [(d, T) for d, T in zip(CUTOFF_DATES, CUTOFFS)
                 if (tdlg_dir(key, T) / "emb.npz").exists()]
        if not avail:
            print(f"\n⚠  No embeddings for {key}")
            continue

        print(f"\n{'='*90}")
        print(f"normalize={norm}   ({len(avail)} snapshots available)   k={args.k}")
        print(f"{'='*90}")

        embs, loc = {}, {}
        print("\n  LOCALIZATION")
        print(f"    {'T':<12}{'% nonzero':>12}{'top 0.1% mass':>16}"
              f"{'ratio p100/p50':>16}{'% |z|<0.01 after scaling':>26}")
        for d, T in avail:
            Z, u = load_embeddings(key, T, args.k)
            embs[d] = (Z, u)
            l = localization(Z)
            loc[d] = l
            print(f"    {d:<12}{l['pct_nonzero']:>11.2f}%{l['mass_top_0.1pct']:>15.2f}%"
                  f"{l['ratio_p100_p50']:>16.2e}{l['pct_abs_z_lt_0.01_after_scaling']:>25.2f}%")

        print("\n  TRANSFER between consecutive snapshots after Procrustes alignment")
        print(f"    {'reference → target':<28}{'shared':>10}{'residual':>18}"
              f"{'control':>10}{'median r':>12}{'dims |r|>0.1':>14}")
        tr = {}
        for (d0, _), (d1, _) in zip(avail, avail[1:]):
            Za, ua = embs[d0]
            Zb, ub = embs[d1]
            t = transfer(Za, ua, Zb, ub)
            tr[f"{d0}->{d1}"] = t
            if t.get("corr_median") is None:
                print(f"    {d0}→{d1:<14}  (too few shared users)")
                continue
            print(f"    {d0}→{d1:<15}{t['n_common']:>10,}"
                  f"{t['residual_before']:>9.3f}→{t['residual_after']:<8.3f}"
                  f"{t['random_control_residual']:>10.3f}"
                  f"{t['corr_median']:>12.4f}"
                  f"{t['n_dims_corr_above_0.1']:>10}/{t['n_dims']}")

        report[norm] = {"key": key, "localization": loc, "transfer": tr}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"\n✓ {out}")


if __name__ == "__main__":
    main()
