# Compute contact and user embeddings with TruncatedSVD of the incidence matrix B.

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.utils.extmath import randomized_svd

from epidemic_contact.config import RUNS_DIR
from epidemic_contact.config_loader import apply_yaml_defaults, load_yaml, save_run_config
from epidemic_contact.data.contacts import encode_nodes, load_all_contacts, sigmoid_weights
from epidemic_contact.data.infections import load_infections

try:
    from torch_geometric.data import Data as PyGData
    HAS_TORCH_GEOMETRIC = True
except ImportError:
    HAS_TORCH_GEOMETRIC = False

FOURTEEN_DAYS_S = 14 * 86_400
PIPELINE = "svd"


def get_run_dir(experiment: str) -> Path:
    run_dir = RUNS_DIR / PIPELINE / experiment
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def build_incidence(edge_idcs: np.ndarray, weights: np.ndarray,
                    n_nodes: int) -> sp.csr_array:
    M = len(edge_idcs)
    contact_idx = np.tile(np.arange(M, dtype=np.int32), 2)
    person_idx  = np.concatenate([edge_idcs[:, 0], edge_idcs[:, 1]]).astype(np.int32)
    vals        = np.tile(weights, 2)

    B = sp.csr_array(
        (vals, (contact_idx, person_idx)), shape=(M, n_nodes), dtype=np.float32
    )
    print(f"✓ Matrix B: {M:,} contacts × {n_nodes:,} users, {B.nnz:,} nonzero entries")
    return B


def compute_embeddings(
    B: sp.csr_array,
    times: np.ndarray,
    sigma_t: float,
    emb_size: int,
    random_state: int = 42,
):
    t_ref  = np.median(times)
    dt     = (times - t_ref) / (2.0 * sigma_t)
    decay  = np.exp(-dt ** 2).astype(np.float32)

    B_coo       = B.tocoo()
    B_coo.data *= decay[B_coo.row]
    B_td        = B_coo.tocsr()
    print(f"→ Applying time decay to B (σ_t = {sigma_t/86400:.1f} days)")

    print(f"→ TruncatedSVD(B, k={emb_size})...")
    U, S, Vt = randomized_svd(
        B_td, n_components=emb_size, random_state=random_state, n_iter=4
    )

    e_emb = (U * S[None, :]).astype(np.float32)
    n_emb = (Vt.T * S[None, :]).astype(np.float32)

    print(f"✓ e_emb: {e_emb.shape} — embeddings for {B.shape[0]:,} contacts")
    print(f"✓ n_emb: {n_emb.shape} — embeddings for {B.shape[1]:,} users")
    print(f"  Singular values: {S[:5].round(3)} ...")
    return e_emb, n_emb, S


def save_outputs(
    e_emb: np.ndarray,
    n_emb: np.ndarray,
    S: np.ndarray,
    edge_idcs: np.ndarray,
    times: np.ndarray,
    durations: np.ndarray,
    weights: np.ndarray,
    infected_edge: np.ndarray,
    id_to_idx: dict,
    params: dict,
    run_dir: Path,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    M  = len(edge_idcs)
    N  = len(id_to_idx)
    n_inf = int(infected_edge.sum())

    def _norm(arr):
        mn, mx = arr.min(), arr.max()
        return ((arr - mn) / (mx - mn + 1e-8)).astype(np.float32)

    infected  = torch.tensor(infected_edge, dtype=torch.bool)
    e_emb_t   = torch.tensor(e_emb, dtype=torch.float32)
    n_emb_t   = torch.tensor(n_emb, dtype=torch.float32)
    x         = torch.tensor(
        np.column_stack([weights, _norm(times), _norm(durations)]), dtype=torch.float32
    )

    if HAS_TORCH_GEOMETRIC:
        data = PyGData(
            x=x,
            e_emb=e_emb_t,
            n_emb=n_emb_t,
            infected=infected,
            num_nodes=M,
        )
    else:
        data = {
            "x": x, "e_emb": e_emb_t, "n_emb": n_emb_t,
            "infected": infected, "num_nodes": M,
        }

    pyg_path = run_dir / "spectral_pyg.pt"
    torch.save(data, pyg_path)
    print(f"✓ Saved PyG data to {pyg_path}")

    device_ids = np.empty(N, dtype=object)
    for dev_id, idx in id_to_idx.items():
        device_ids[idx] = dev_id

    np.savez(
        run_dir / "spectral_meta.npz",
        edge_idcs=edge_idcs,
        times=times,
        durations=durations,
        weights=weights,
        infected_edge=infected_edge,
        device_ids=device_ids,
        e_emb=e_emb,
        n_emb=n_emb,
        singular_values=S,
    )

    summary = {
        "contacts":              M,
        "persons":               N,
        "emb_dim":               int(e_emb.shape[1]),
        "singular_values_top5":  S[:5].round(4).tolist(),
        "infected_contacts":     int(n_inf),
        "infected_pct":          round(100 * n_inf / max(M, 1), 2),
        "params":                params,
    }
    print("\n" + json.dumps(summary, indent=2))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n✓ Saved results to {run_dir}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Compute spectral embeddings with TruncatedSVD of the incidence matrix",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
  uv run python -m epidemic_contact.legacy.svd.build_spectral --config configs/svd/peak_2020.yaml
  uv run python -m epidemic_contact.legacy.svd.build_spectral --experiment peak_2020 --date-start 2020-04-05 --date-end 2020-04-20
  uv run python -m epidemic_contact.legacy.svd.build_spectral --experiment peak_2020_svd32 --emb-size 32
""",
    )
    p.add_argument("--config",     type=str, default=None, metavar="YAML",
                   help="YAML configuration file (configs/svd/*.yaml)")
    p.add_argument("--experiment", type=str, default=None, metavar="NAME",
                   help="Experiment name for output/runs/svd/<name>/")
    p.add_argument("--date-start", type=str, default=None, metavar="YYYY-MM-DD")
    p.add_argument("--date-end",   type=str, default=None, metavar="YYYY-MM-DD")
    p.add_argument("--sigma-t", type=float, default=float(FOURTEEN_DAYS_S),
                   help=f"Time decay in seconds (default: 14 days = {FOURTEEN_DAYS_S})")
    p.add_argument("--sigmoid-threshold", type=float, default=900.0)
    p.add_argument("--sigmoid-scale",     type=float, default=300.0)
    p.add_argument("--emb-size", type=int, default=16)
    p.add_argument("--random-state", type=int, default=42)

    pre, _ = p.parse_known_args()
    if pre.config:
        apply_yaml_defaults(p, pre.config)

    return p.parse_args()


def main():
    args = parse_args()

    if not args.experiment:
        raise ValueError(
            "An experiment name is required.\n"
            "  Config: --config configs/svd/peak_2020.yaml\n"
            "  CLI:    --experiment april_2020 --date-start ... --date-end ..."
        )

    cfg = load_yaml(args.config) if args.config else {}

    params = {
        "experiment":          args.experiment,
        "date_start":          args.date_start or "(all)",
        "date_end":            args.date_end   or "(all)",
        "sigma_t_days":        args.sigma_t / 86_400,
        "sigmoid_threshold_s": args.sigmoid_threshold,
        "sigmoid_scale_s":     args.sigmoid_scale,
        "emb_size":            args.emb_size,
        "random_state":        args.random_state,
    }

    print(f"\n{'='*55}")
    print("Spectral baseline with TruncatedSVD embeddings")
    print(f"Experiment: {args.experiment}")
    print(f"{'='*55}")
    for k, v in params.items():
        print(f"  {k}: {v}")
    print()

    df = load_all_contacts(args.date_start, args.date_end)

    edge_idcs, id_to_idx = encode_nodes(df)
    times     = df["o_s"].to_numpy(dtype=np.float64)
    durations = df["contact_duration_sec"].to_numpy(dtype=np.float64)
    n_nodes   = len(id_to_idx)

    weights = sigmoid_weights(durations, args.sigmoid_threshold, args.sigmoid_scale)
    print(f"✓ Sigmoid weights: min={weights.min():.3f}  mean={weights.mean():.3f}  max={weights.max():.3f}")

    infected_ids = load_infections()
    src_inf_ts = df["src_device_id"].map(infected_ids)
    dst_inf_ts = df["dst_device_id"].map(infected_ids)
    contact_ts = df["o_s"]
    src_infected_after = (~src_inf_ts.isna()) & (src_inf_ts >= contact_ts)
    dst_infected_after = (~dst_inf_ts.isna()) & (dst_inf_ts >= contact_ts)
    infected_edge = (src_infected_after | dst_infected_after).to_numpy(dtype=bool)
    n_causal = infected_edge.sum()
    n_static = (df["src_device_id"].isin(infected_ids) | df["dst_device_id"].isin(infected_ids)).sum()
    print(f"✓ {n_causal:,} positive contacts using diagnosis dates ({n_static:,} with static labels)")

    B = build_incidence(edge_idcs, weights, n_nodes)

    e_emb, n_emb, S = compute_embeddings(
        B, times, args.sigma_t, args.emb_size, args.random_state
    )

    run_dir = get_run_dir(args.experiment)
    save_run_config(cfg, run_dir)
    save_outputs(
        e_emb, n_emb, S,
        edge_idcs, times, durations, weights, infected_edge, id_to_idx, params,
        run_dir=run_dir,
    )
    print(f"\n→ Classify with: uv run python -m epidemic_contact.legacy.svd.classify --run {args.experiment}")


if __name__ == "__main__":
    main()
