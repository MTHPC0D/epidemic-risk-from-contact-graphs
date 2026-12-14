# Compute distances between contact nodes associated with diagnosed users in the TDLG.

import argparse

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

from epidemic_contact.config import OUTPUT_DIR

TDLG_DIR = OUTPUT_DIR / "line_graph"


def load_data():
    tdlg_path = TDLG_DIR / "tdlg_sparse.npz"
    meta_path = TDLG_DIR / "tdlg_meta.npz"

    if not tdlg_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing TDLG files in {TDLG_DIR}.\n"
            "Supply the legacy tdlg_sparse.npz and tdlg_meta.npz files."
        )

    tdlg = sp.load_npz(tdlg_path)
    meta = np.load(meta_path, allow_pickle=True)
    return tdlg, meta


def to_distance_matrix(tdlg: sp.csr_matrix, mode: str) -> sp.csr_matrix:
    dist = tdlg.astype(np.float64).copy()
    if mode == "weighted":
        dist.data = -np.log(np.clip(dist.data, 1e-10, None))
    else:
        dist.data = np.ones_like(dist.data)
    return dist


def compute_infected_distances(dist_matrix: sp.csr_matrix, infected_mask: np.ndarray):
    infected_idcs = np.where(infected_mask)[0]
    n_inf = len(infected_idcs)

    if n_inf == 0:
        print("⚠  No positive nodes in the TDLG.")
        return None, infected_idcs

    print(f"→ Computing shortest paths from {n_inf:,} positive nodes with Dijkstra...")

    all_dists = shortest_path(
        dist_matrix,
        method="D",
        directed=False,
        indices=infected_idcs,
        return_predecessors=False,
    )

    inf_to_inf = all_dists[:, infected_idcs]
    return inf_to_inf, infected_idcs


def print_stats_and_save(
    inf_to_inf: np.ndarray,
    infected_idcs: np.ndarray,
    top_n: int,
    mode: str,
) -> None:
    n = len(infected_idcs)

    result = inf_to_inf.copy()
    np.fill_diagonal(result, np.inf)

    finite_mask = np.isfinite(result)
    finite_vals = result[finite_mask]

    n_pairs = n * (n - 1) // 2
    n_reachable = int(np.triu(finite_mask, k=1).sum())
    n_unreachable = n_pairs - n_reachable

    print(f"\n{'='*52}")
    print(f"Distances between positive nodes in L(G) [{mode}]")
    print(f"{'='*52}")
    print(f"  Positive nodes (contacts): {n:,}")
    print(f"  Total pairs:               {n_pairs:,}")
    print(f"  Reachable pairs:           {n_reachable:,}")
    print(f"  Unreachable pairs:         {n_unreachable:,}")

    if finite_vals.size > 0:
        print(f"\n  Minimum distance: {finite_vals.min():.4f}")
        print(f"  Mean distance:    {finite_vals.mean():.4f}")
        print(f"  Median distance:  {np.median(finite_vals):.4f}")
        print(f"  Maximum distance: {finite_vals.max():.4f}")

        if top_n > 0:
            upper = np.triu(result, k=1)
            flat = upper.ravel()
            finite_flat_idx = np.where(np.isfinite(flat))[0]
            if len(finite_flat_idx) > 0:
                best_k = min(top_n, len(finite_flat_idx))
                best_idx = finite_flat_idx[np.argsort(flat[finite_flat_idx])[:best_k]]
                print(f"\n  Closest {best_k} pairs:")
                print(f"  {'Node i (L(G))':>14} {'Node j (L(G))':>14} {'Distance':>12}")
                print(f"  {'-'*42}")
                for idx in best_idx:
                    i, j = divmod(idx, n)
                    d = result[i, j]
                    print(
                        f"  {infected_idcs[i]:>14} {infected_idcs[j]:>14} {d:>12.4f}"
                    )

    out_path = TDLG_DIR / f"distances_{mode}.npz"
    np.savez(out_path, inf_to_inf=inf_to_inf, infected_idcs=infected_idcs)
    print(f"\n✓ Saved distance matrix to {out_path}")
    print(
        "  (inf_to_inf[i,j] gives the distance from positive contact i to positive contact j)"
    )


def parse_args():
    p = argparse.ArgumentParser(
        description="Find distances between positive contacts in the TDLG"
    )
    p.add_argument(
        "--mode", choices=["weighted", "hops"], default="weighted",
        help="Distance metric (default: weighted, using negative log TDLG weights)",
    )
    p.add_argument(
        "--top", type=int, default=10, metavar="N",
        help="Show the N closest pairs (default: 10)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    print(f"\n{'='*50}")
    print(f"Computing distances [mode={args.mode}]")
    print(f"{'='*50}")

    tdlg, meta = load_data()
    infected_edge = meta["infected_edge"]

    print(f"✓ Loaded TDLG with {tdlg.shape[0]:,} nodes and {tdlg.nnz // 2:,} edges")
    print(f"✓ {int(infected_edge.sum()):,} positive nodes in L(G)")

    dist_matrix = to_distance_matrix(tdlg, args.mode)
    inf_to_inf, infected_idcs = compute_infected_distances(dist_matrix, infected_edge)

    if inf_to_inf is not None:
        print_stats_and_save(inf_to_inf, infected_idcs, args.top, args.mode)


if __name__ == "__main__":
    main()
