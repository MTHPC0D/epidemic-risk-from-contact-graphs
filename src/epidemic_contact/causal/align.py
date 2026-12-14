# Align spectral embeddings across snapshots (P0).
#
# Each snapshot has its own eigendecomposition. Eigenvector signs are
# arbitrary, and bases may rotate within nearly degenerate eigenspaces.
# A coordinate learned on the training snapshot may therefore represent
# a different direction in the validation and test snapshots.
#
# Solve the orthogonal Procrustes problem on users present in both snapshots.
#     R* = argmin_{RᵀR=I} ‖ Z_src[common] R − Z_ref[common] ‖_F
#        = U Vᵀ   where   U S Vᵀ = SVD( Z_src[common]ᵀ Z_ref[common] )
#
# Alignment uses only the embedding geometry, without labels or data
# beyond each snapshot's own cutoff.

import numpy as np


def procrustes_rotation(Z_src: np.ndarray, Z_ref: np.ndarray) -> np.ndarray:
    """Find the orthogonal rotation R that minimizes ‖Z_src R − Z_ref‖_F."""
    M = Z_src.T.astype(np.float64) @ Z_ref.astype(np.float64)
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return (U @ Vt).astype(np.float32)


def align_to_reference(
    Z_src: np.ndarray,
    users_src: np.ndarray,
    Z_ref: np.ndarray,
    users_ref: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Align Z_src to Z_ref using shared users."""
    common, idx_src, idx_ref = np.intersect1d(
        users_src, users_ref, assume_unique=False, return_indices=True
    )
    info = {
        "n_common":      int(len(common)),
        "pct_of_src":    round(100 * len(common) / max(len(users_src), 1), 2),
        "pct_of_ref":    round(100 * len(common) / max(len(users_ref), 1), 2),
    }
    if len(common) < Z_src.shape[1] * 10:
        info["aligned"] = False
        info["reason"] = f"too few shared users ({len(common)})"
        return Z_src.copy(), info

    A = Z_src[idx_src]
    B = Z_ref[idx_ref]
    R = procrustes_rotation(A, B)

    def _res(X, Y):
        return float(np.linalg.norm(X - Y) / max(np.linalg.norm(Y), 1e-12))

    info.update({
        "aligned":          True,
        "residual_before":     round(_res(A, B), 4),
        "residual_after":     round(_res(A @ R, B), 4),
        "det_R":            round(float(np.linalg.det(R.astype(np.float64))), 4),
        "orthogonality":    round(float(np.abs(
            R.T.astype(np.float64) @ R.astype(np.float64) - np.eye(R.shape[0])
        ).max()), 8),
    })
    return (Z_src @ R).astype(np.float32), info


def align_fold(
    embs: dict[str, tuple[np.ndarray, np.ndarray]],
    reference: str,
) -> tuple[dict[str, np.ndarray], dict]:
    """Align each snapshot in a fold to the reference (training) snapshot.

    The embs mapping associates each role with its (n_emb, users) pair.
    The reference role defines the target coordinate system.
    """
    Z_ref, users_ref = embs[reference]
    out  = {reference: Z_ref}
    info = {reference: {"aligned": True, "reference": True}}
    for role, (Z, users) in embs.items():
        if role == reference:
            continue
        out[role], info[role] = align_to_reference(Z, users, Z_ref, users_ref)
    return out, info
