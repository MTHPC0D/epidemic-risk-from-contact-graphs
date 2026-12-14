# Per-snapshot TDLG (P0), weight ablations (P6) and spectral dimension (P7).
#
# Weight variants share the same support (a common endpoint and a time gap within 3σ).
#   full        A_ij = w_i w_j exp(-Δt² / 2σ²)      — reference weights
#   no_gaussian A_ij = w_i w_j                      — P6.A isolates temporal decay
#   no_duration A_ij = exp(-Δt² / 2σ²)              — P6.B isolates duration weighting
#
# Run eigsh once with k_max (default 32) and order eigenvectors by
# decreasing |λ|. P7 reuses the first 8, 16 or 32 columns of that basis
# without a separate eigendecomposition for each dimension.
#
# Usage
#   uv run python -m epidemic_contact.causal.tdlg --d-min 900 --sigma 7200
#   uv run python -m epidemic_contact.causal.tdlg --d-min 900 --sigma 3600 14400
#   uv run python -m epidemic_contact.causal.tdlg --variant no_gaussian no_duration
#   uv run python -m epidemic_contact.causal.tdlg --max-degree 250 1000
#   uv run python -m epidemic_contact.causal.tdlg --measure-cap        # P8 pair loss

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from epidemic_contact.causal.protocol import CUTOFFS, ts
from epidemic_contact.causal.snapshot import load_snapshot
from epidemic_contact.causal.spec import OBS_DAYS, TDLG_DEFAULTS, embedding_path, tdlg_key

VARIANTS = ("full", "no_gaussian", "no_duration")
K_MAX = 32


def tdlg_dir(key: str, T: float) -> Path:
    return embedding_path(key, ts(T))


def _atomic_write(path: Path, text: str) -> None:
    """Write to a temporary file before renaming it.

    A resumed run must never treat an incomplete file as a valid result."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _peak_rss_gb() -> float:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def build_adjacency(
    src: np.ndarray,
    dst: np.ndarray,
    times: np.ndarray,
    weights: np.ndarray,
    sigma: float,
    variant: str,
    max_degree: int,
    cutoff_sigmas: float,
    cap_mode: str = "random",
    seed: int = 0,
    measure_cap: bool = False,
    normalize: str = "none",
) -> tuple[sp.csr_array, dict]:
    """Build the temporal line graph adjacency using sparse matrices throughout."""
    t0 = time.perf_counter()
    n_contacts = len(times)
    cutoff     = cutoff_sigmas * sigma
    two_sig_sq = 2.0 * sigma ** 2

    persons  = np.concatenate([src, dst]).astype(np.int64)
    contacts = np.tile(np.arange(n_contacts, dtype=np.int64), 2)
    t_flat   = np.tile(times, 2)
    w_flat   = np.tile(weights, 2)

    order    = np.lexsort((t_flat, persons))
    persons  = persons[order]
    contacts = contacts[order]
    t_flat   = t_flat[order]
    w_flat   = w_flat[order]

    starts = np.flatnonzero(np.r_[True, persons[1:] != persons[:-1]])
    ends   = np.r_[starts[1:], len(persons)]

    rng = np.random.default_rng(seed)
    rows_b, cols_b, vals_b = [], [], []
    n_pairs = n_pairs_uncapped = n_pairs_from_capped = 0
    n_capped_persons = 0

    for start, end in zip(starts, ends):
        count = end - start
        if count < 2:
            continue

        c_idx = contacts[start:end]
        c_t   = t_flat[start:end]
        c_w   = w_flat[start:end]

        was_capped = count > max_degree
        if was_capped:
            n_capped_persons += 1
            if measure_cap:
                # P8 counts pairs within the time window that the degree cap removes.
                d_full = c_t[None, :] - c_t[:, None]
                n_pairs_uncapped += int(np.count_nonzero((d_full > 0) & (d_full < cutoff)))
                del d_full
            if cap_mode == "random":
                sel = np.sort(rng.choice(count, size=max_degree, replace=False))
            else:                                  # "first" reproduces the original behavior
                sel = np.arange(max_degree)
            c_idx, c_t, c_w = c_idx[sel], c_t[sel], c_w[sel]

        dt = c_t[None, :] - c_t[:, None]
        p, q = np.nonzero((dt > 0) & (dt < cutoff))
        if len(p) == 0:
            continue

        if variant == "full":
            v = c_w[p] * c_w[q] * np.exp(-dt[p, q] ** 2 / two_sig_sq)
        elif variant == "no_gaussian":
            v = c_w[p] * c_w[q]
        elif variant == "no_duration":
            v = np.exp(-dt[p, q] ** 2 / two_sig_sq)
        else:
            raise ValueError(f"unknown variant: {variant!r}")

        v = v.astype(np.float32)
        rows_b.append(c_idx[p]); cols_b.append(c_idx[q]); vals_b.append(v)
        rows_b.append(c_idx[q]); cols_b.append(c_idx[p]); vals_b.append(v)
        n_pairs += len(p)
        if was_capped:
            n_pairs_from_capped += len(p)

    if rows_b:
        rows = np.concatenate(rows_b); cols = np.concatenate(cols_b)
        vals = np.concatenate(vals_b)
    else:
        rows = cols = np.array([], dtype=np.int64); vals = np.array([], dtype=np.float32)

    A = sp.coo_array((vals, (rows, cols)),
                     shape=(n_contacts, n_contacts), dtype=np.float32).tocsr()
    A.sum_duplicates()

    if normalize == "sym":
        # On raw adjacency, the densest cliques dominate the eigenvectors.
        # About 0.1% of nodes capture 98% of the mass, leaving most users
        # with values close to zero after standardization.
        # D^-1/2 A D^-1/2 bounds the spectrum in [-1, 1] and can reduce localization.
        deg  = np.asarray(A.sum(axis=1)).ravel()
        dinv = (1.0 / np.sqrt(np.maximum(deg, 1e-12))).astype(np.float32)
        row  = np.repeat(np.arange(A.shape[0], dtype=np.int64), np.diff(A.indptr))
        A.data *= dinv[row] * dinv[A.indices]
        del row
        print("    Applied symmetric normalization D^-1/2 A D^-1/2", flush=True)

    stats = {
        "n_tdlg_nodes":       int(n_contacts),
        "n_tdlg_pairs":       int(n_pairs),
        "n_tdlg_nnz":         int(A.nnz),
        "density":            float(A.nnz) / max(float(n_contacts) ** 2, 1.0),
        "n_users_capped": int(n_capped_persons),
        "n_pairs_removed_by_cap": (int(n_pairs_uncapped - n_pairs_from_capped)
                                     if measure_cap else None),
        "pct_pairs_removed_by_cap": (
            round(100 * (n_pairs_uncapped - n_pairs_from_capped)
                  / max(n_pairs_uncapped + n_pairs - n_pairs_from_capped, 1), 2)
            if measure_cap else None),
        "adjacency_seconds":  round(time.perf_counter() - t0, 1),
        "adjacency_mb":       round(A.nnz * 8 / 1e6, 1),
    }
    print(f"    Sparse A: {n_contacts:,}², {A.nnz:,} nonzero entries "
          f"(density {stats['density']:.2e}, {stats['adjacency_mb']:.0f} MB) "
          f"in {stats['adjacency_seconds']:.0f}s", flush=True)
    return A, stats


def spectral_embeddings(A: sp.csr_array, k_max: int, seed: int = 0,
                        tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute TDLG eigenvectors with a fixed starting vector for eigsh.

    A tolerance of 1e-6 reduces the iteration count compared with machine
    precision. The downstream model standardizes the embedding coordinates.
    """
    t0 = time.perf_counter()
    k  = min(k_max, A.shape[0] - 2)
    v0 = np.random.default_rng(seed).standard_normal(A.shape[0])

    print(f"    eigsh(k={k}, fixed v0, tol={tol:g}) ...", flush=True)
    evals, evecs = sp.linalg.eigsh(A, k=k, v0=v0, tol=tol)

    idx   = np.argsort(np.abs(evals))[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]
    e_emb = (np.sqrt(np.abs(evals))[None, :] * evecs).astype(np.float32)

    stats = {"k_max": int(k), "eigsh_seconds": round(time.perf_counter() - t0, 1),
             "eigsh_tol": float(tol),
             "eval_top": float(evals[0]), "eval_min_abs": float(np.abs(evals[-1]))}
    print(f"    ✓ eigsh took {stats['eigsh_seconds']:.0f}s  (λ₀={evals[0]:.3f})", flush=True)
    return e_emb, evals, stats


def pool_to_users(e_emb: np.ndarray, src: np.ndarray, dst: np.ndarray,
                  weights: np.ndarray, n_users: int) -> np.ndarray:
    """Average incident contact embeddings using duration weights."""
    t0 = time.perf_counter()
    k   = e_emb.shape[1]
    acc = np.zeros((n_users, k), dtype=np.float64)
    wsum = np.zeros(n_users, dtype=np.float64)
    contrib = weights[:, None].astype(np.float64) * e_emb

    np.add.at(acc, src, contrib)
    np.add.at(acc, dst, contrib)
    np.add.at(wsum, src, weights)
    np.add.at(wsum, dst, weights)

    acc /= np.maximum(wsum, 1e-8)[:, None]
    print(f"    Pooled contacts into user embeddings in {time.perf_counter()-t0:.0f}s", flush=True)
    return acc.astype(np.float32)


def build_for_snapshot(T: float, d_min: float, obs_days: int, sigma: float,
                       variant: str, max_degree: int, cutoff_sigmas: float,
                       k_max: int, cap_mode: str, seed: int,
                       measure_cap: bool = False, tol: float = 1e-6,
                       normalize: str = "none") -> dict:
    snap = load_snapshot(d_min, obs_days, T)
    src, dst = snap["src"].astype(np.int64), snap["dst"].astype(np.int64)
    n_users  = len(snap["users"])

    A, st_adj = build_adjacency(
        src, dst, snap["times"], snap["weights"], sigma, variant,
        max_degree, cutoff_sigmas, cap_mode, seed, measure_cap, normalize,
    )
    e_emb, evals, st_eig = spectral_embeddings(A, k_max, seed, tol)
    del A
    t0 = time.perf_counter()
    n_emb = pool_to_users(e_emb, src, dst, snap["weights"], n_users)
    st_pool = {"pooling_seconds": round(time.perf_counter() - t0, 1)}
    del e_emb

    stats = {**st_adj, **st_eig, **st_pool,
             "n_users": int(n_users), "peak_rss_gb": round(_peak_rss_gb(), 1)}
    return {"n_emb": n_emb, "evals": evals, "users": snap["users"], "stats": stats}


def load_embeddings(key: str, T: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the first k embedding columns and the corresponding user IDs."""
    path = tdlg_dir(key, T) / "emb.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing TDLG embeddings: {path}")
    z = np.load(path, allow_pickle=False)
    n_emb = z["n_emb"]
    if k > n_emb.shape[1]:
        raise ValueError(f"k={k} exceeds k_max={n_emb.shape[1]} for {path}")
    return n_emb[:, :k], z["users"]


def parse_args():
    p = argparse.ArgumentParser(description="Build per-snapshot TDLG embeddings (P0/P6/P7)")
    p.add_argument("--d-min",      type=float, nargs="+", default=[TDLG_DEFAULTS["d_min"]])
    p.add_argument("--obs-days",   type=int,   default=OBS_DAYS)
    p.add_argument("--sigma",      type=float, nargs="+", default=[TDLG_DEFAULTS["sigma_t"]])
    p.add_argument("--variant",    type=str,   nargs="+", default=["full"], choices=VARIANTS)
    p.add_argument("--max-degree", type=int,   nargs="+", default=[TDLG_DEFAULTS["max_degree"]])
    p.add_argument("--cutoff-sigmas", type=float, default=TDLG_DEFAULTS["cutoff_sigmas"])
    p.add_argument("--k-max",      type=int,   default=K_MAX)
    p.add_argument("--tol",        type=float, default=1e-6,
                   help="eigsh tolerance (0 for machine precision, default: 1e-6)")
    p.add_argument("--cap-mode",   type=str,   default="random", choices=["random", "first"])
    p.add_argument("--normalize",  type=str,   default="none", choices=["none", "sym"],
                   help="Adjacency normalization before eigsh. 'sym' applies D^-1/2 A D^-1/2 "
                        "to reduce eigenvector localization (default: none)")
    p.add_argument("--seed",       type=int,   default=0)
    p.add_argument("--measure-cap", action="store_true",
                   help="P8: count the actual TDLG pairs lost to the degree cap "
                        "(expensive, best run on a single diagnostic snapshot)")
    p.add_argument("--cutoffs",    type=str,   nargs="*", default=None,
                   help="Subset of cutoff dates (default: all)")
    p.add_argument("--force",      action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    from epidemic_contact.causal.protocol import to_ts
    cutoffs = [to_ts(d) for d in args.cutoffs] if args.cutoffs else list(CUTOFFS)

    combos = [(dm, sg, va, md)
              for dm in args.d_min for sg in args.sigma
              for va in args.variant for md in args.max_degree]
    print(f"\n{'='*72}")
    print(f"Causal TDLG — {len(combos)} configurations × {len(cutoffs)} snapshots")
    print(f"{'='*72}")

    for d_min, sigma, variant, max_degree in combos:
        key = tdlg_key(d_min, args.obs_days, sigma, variant, max_degree,
                       args.cutoff_sigmas, args.normalize)
        print(f"\n── {key}")
        print(f"   support = {args.cutoff_sigmas:g}σ = "
              f"{args.cutoff_sigmas*sigma/3600:.1f} h", flush=True)
        for T in cutoffs:
            out = tdlg_dir(key, T)
            if (out / "emb.npz").exists() and not args.force:
                print(f"  T={ts(T)}  ✓ already present, skipping")
                continue
            print(f"  T={ts(T)} ...", flush=True)
            res = build_for_snapshot(
                T, d_min, args.obs_days, sigma, variant, max_degree,
                args.cutoff_sigmas, args.k_max, args.cap_mode, args.seed,
                args.measure_cap, args.tol, args.normalize,
            )
            out.mkdir(parents=True, exist_ok=True)
            tmp = out / "emb.npz.tmp"
            # Pass a file handle so np.savez_compressed preserves the temporary
            # filename instead of appending an extra ".npz" suffix.
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, n_emb=res["n_emb"],
                                    evals=res["evals"], users=res["users"])
            tmp.replace(out / "emb.npz")
            meta = {**res["stats"], "T": ts(T), "key": key, "sigma_t_s": sigma,
                    "cutoff_s": args.cutoff_sigmas * sigma, "variant": variant,
                    "max_degree": max_degree, "cap_mode": args.cap_mode,
                    "normalize": args.normalize,
                    "d_min_s": d_min, "seed": args.seed,
                    "disk_mb": round((out / "emb.npz").stat().st_size / 1e6, 1)}
            _atomic_write(out / "meta.json", json.dumps(meta, indent=2))
            print(f"    ✓ {out}")


if __name__ == "__main__":
    main()
