# Extract user-level TDLG embeddings following Chanpuriya et al. (2022).

import argparse
import json

import numpy as np
import scipy.sparse as sp
import torch

from epidemic_contact.config import RUNS_DIR
from epidemic_contact.config_loader import apply_yaml_defaults, load_yaml, save_run_config
from epidemic_contact.data.contacts import encode_nodes, load_all_contacts, sigmoid_weights
from epidemic_contact.data.infections import load_infections
from epidemic_contact.legacy.metrics.plots import save_embedding_plot

PIPELINE = "tdlg_embed"
TDLG_EMBED_DIR = RUNS_DIR / PIPELINE


def compute_contact_weights(
    durations: np.ndarray,
    sigmoid_threshold: float,
    sigmoid_scale: float,
) -> np.ndarray:
    return sigmoid_weights(durations, sigmoid_threshold, sigmoid_scale)


def build_tdlg(
    edges: np.ndarray,
    times: np.ndarray,
    contact_weights: np.ndarray,
    sigma_t: float,
    n_contacts: int,
    n_persons: int,
    max_degree: int = 500,
) -> sp.csr_array:
    cutoff     = 3.0 * sigma_t
    two_sig_sq = 2.0 * sigma_t ** 2

    persons_flat  = np.concatenate([edges[:, 0], edges[:, 1]])
    contacts_flat = np.concatenate([np.arange(n_contacts, dtype=np.int32),
                                    np.arange(n_contacts, dtype=np.int32)])
    times_flat    = np.concatenate([times, times])
    weights_flat  = np.concatenate([contact_weights, contact_weights])

    sort_idx    = np.lexsort((times_flat, persons_flat))
    persons_s   = persons_flat[sort_idx]
    contacts_s  = contacts_flat[sort_idx]
    times_s     = times_flat[sort_idx]
    weights_s   = weights_flat[sort_idx]

    change    = np.empty(len(persons_s), dtype=bool)
    change[0] = True
    change[1:] = persons_s[1:] != persons_s[:-1]
    starts    = np.where(change)[0]
    ends      = np.append(starts[1:], len(persons_s))

    n_unique = len(starts)
    print(f"  {n_unique:,} users  |  window ±{cutoff/3600:.1f}h (σ_t={sigma_t/3600:.1f}h)")

    row_bufs, col_bufs, val_bufs = [], [], []
    n_pairs = 0

    for start, end in zip(starts, ends):
        count = end - start
        if count < 2:
            continue
        if count > max_degree:
            end   = start + max_degree
            count = max_degree

        c_idx = contacts_s[start:end]
        c_t   = times_s[start:end]
        c_w   = weights_s[start:end]

        dt = c_t[None, :] - c_t[:, None]

        p_arr, q_arr = np.where((dt > 0) & (dt < cutoff))
        if len(p_arr) == 0:
            continue

        vals = c_w[p_arr] * c_w[q_arr] * np.exp(-dt[p_arr, q_arr] ** 2 / two_sig_sq)

        row_bufs.append(c_idx[p_arr].astype(np.int32))
        col_bufs.append(c_idx[q_arr].astype(np.int32))
        val_bufs.append(vals.astype(np.float32))
        row_bufs.append(c_idx[q_arr].astype(np.int32))
        col_bufs.append(c_idx[p_arr].astype(np.int32))
        val_bufs.append(vals.astype(np.float32))
        n_pairs += len(p_arr)

    print(f"  {n_pairs:,} pairs (nonzeros/2 before aggregation)")

    if row_bufs:
        rows = np.concatenate(row_bufs)
        cols = np.concatenate(col_bufs)
        vals = np.concatenate(val_bufs)
    else:
        rows = cols = np.array([], dtype=np.int32)
        vals = np.array([], dtype=np.float32)

    A = sp.coo_array(
        (vals, (rows, cols)), shape=(n_contacts, n_contacts), dtype=np.float32
    ).tocsr()
    print(f"✓ TDLG A : ({A.shape[0]:,} × {A.shape[1]:,}), {A.nnz:,} NNZ, "
          f"~{A.nnz * 4 / 1e6:.0f} MB")
    return A


def compute_edge_embeddings(
    A: sp.csr_array,
    emb_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    k = min(emb_size, A.shape[0] - 2)
    print(f"  → eigsh(A, k={k})  A.shape={A.shape}  A.nnz={A.nnz:,}")
    evals, evecs = sp.linalg.eigsh(A, k=k)

    idx   = np.argsort(np.abs(evals))[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]

    e_emb = (np.sqrt(np.abs(evals))[None, :] * evecs).astype(np.float32)
    print(f"✓ e_emb : {e_emb.shape}  (evals[0]={evals[0]:.3f})")
    return e_emb, evals


def compute_node_embeddings(
    e_emb: np.ndarray,
    edges: np.ndarray,
    contact_weights: np.ndarray,
    n_persons: int,
) -> np.ndarray:
    k = e_emb.shape[1]
    n_emb      = np.zeros((n_persons, k), dtype=np.float64)
    weight_sum = np.zeros(n_persons,      dtype=np.float64)

    np.add.at(n_emb,      edges[:, 0], contact_weights[:, None] * e_emb)
    np.add.at(n_emb,      edges[:, 1], contact_weights[:, None] * e_emb)
    np.add.at(weight_sum, edges[:, 0], contact_weights)
    np.add.at(weight_sum, edges[:, 1], contact_weights)

    weight_sum = np.maximum(weight_sum, 1e-8)
    n_emb /= weight_sum[:, None]
    print(f"✓ User embeddings n_emb: {n_emb.shape}")
    return n_emb.astype(np.float32)


def build_person_labels(
    id_to_idx: dict,
    infected_dict: dict,
    first_contact_time: np.ndarray,
) -> np.ndarray:
    n_persons = len(id_to_idx)
    labels = np.zeros(n_persons, dtype=np.int32)
    n_causal = 0

    for dev_id, idx in id_to_idx.items():
        if str(dev_id) in infected_dict:
            if infected_dict[str(dev_id)] >= first_contact_time[idx]:
                labels[idx] = 1
                n_causal += 1

    n_total_infected = sum(1 for dev_id in id_to_idx if str(dev_id) in infected_dict)
    print(f"✓ Labels: {n_causal:,} users positive after first contact "
          f"(/ {n_total_infected:,} diagnosed / {n_persons:,} users, "
          f"{100 * n_causal / max(n_persons, 1):.2f}%)")
    return labels


def parse_args():
    p = argparse.ArgumentParser(
        description="Extract user-level TDLG embeddings",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
  uv run python -m epidemic_contact.legacy.tdlg.embed --config configs/tdlg_embed/peak_2020_base.yaml
  uv run python -m epidemic_contact.legacy.tdlg.embed --experiment peak_2020_base --date-start 2020-04-05 --date-end 2020-04-20
  uv run python -m epidemic_contact.legacy.tdlg.embed --help
""",
    )
    p.add_argument("--config",            type=str,   default=None, metavar="YAML",
                   help="YAML configuration file (configs/tdlg_embed/*.yaml)")
    p.add_argument("--experiment",        type=str,   default=None, metavar="NAME",
                   help="Experiment name for output/runs/tdlg_embed/<name>/")
    p.add_argument("--date-start",        type=str,   default=None, metavar="YYYY-MM-DD")
    p.add_argument("--date-end",          type=str,   default=None, metavar="YYYY-MM-DD")
    p.add_argument("--emb-size",          type=int,   default=16)
    p.add_argument("--sigma-t",           type=float, default=None)
    p.add_argument("--max-degree",        type=int,   default=500)
    p.add_argument("--sigmoid-threshold", type=float, default=900.0)
    p.add_argument("--sigmoid-scale",     type=float, default=300.0)
    p.add_argument("--min-duration",      type=float, default=0.0)
    p.add_argument("--train-ratio",       type=float, default=0.7,
                   help="Training fraction used to color the train/test split in the plot")
    p.add_argument("--no-plot",           action="store_true")

    pre, _ = p.parse_known_args()
    if pre.config:
        apply_yaml_defaults(p, pre.config)

    return p.parse_args()


def run(args: "argparse.Namespace") -> None:
    if not args.experiment:
        raise ValueError(
            "An experiment name is required.\n"
            "  Config: --config configs/tdlg_embed/peak_2020_base.yaml\n"
            "  CLI:    --experiment peak_2020_base --date-start ... --date-end ..."
        )
    if not args.date_start or not args.date_end:
        raise ValueError("Provide --date-start and --date-end directly or via --config.")

    cfg = load_yaml(args.config) if args.config else {}

    run_dir = TDLG_EMBED_DIR / args.experiment
    run_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.experiment

    df = load_all_contacts(args.date_start, args.date_end)

    if args.min_duration > 0:
        n_before = len(df)
        df = df[df["contact_duration_sec"] >= args.min_duration].reset_index(drop=True)
        n_after = len(df)
        print(f"  Hard cutoff ≥ {args.min_duration:.0f}s : {n_before:,} → {n_after:,} contacts "
              f"({100 * (n_before - n_after) / max(n_before, 1):.1f}% filtered out)")

    times     = df["o_s"].to_numpy(dtype=np.float64)
    durations = df["contact_duration_sec"].to_numpy(dtype=np.float64)

    edges, id_to_idx = encode_nodes(df)
    n_contacts = len(edges)
    n_persons  = len(id_to_idx)

    if args.sigma_t is not None:
        sigma_t = args.sigma_t
    else:
        t_range = float(times.max() - times.min())
        sigma_t = max(0.01 * t_range, 3600.0)

    print(f"\n{'='*60}")
    print(f"TDLG Embeddings — {run_name}")
    print(f"  contacts={n_contacts:,}  users={n_persons:,}")
    print(f"  emb_size={args.emb_size}  σ_t={sigma_t:.0f}s ({sigma_t/3600:.2f}h)")
    print(f"{'='*60}\n")

    df["src_idx"] = edges[:, 0]
    df["dst_idx"] = edges[:, 1]
    first_contact_time = np.full(n_persons, np.inf, dtype=np.float64)
    t_src = df.groupby("src_idx")["o_s"].min()
    t_dst = df.groupby("dst_idx")["o_s"].min()
    np.minimum.at(first_contact_time, t_src.index.to_numpy(), t_src.values)
    np.minimum.at(first_contact_time, t_dst.index.to_numpy(), t_dst.values)
    first_contact_time[first_contact_time == np.inf] = times.min()

    print("→ Computing sigmoid weights per contact ...")
    contact_weights = compute_contact_weights(
        durations, args.sigmoid_threshold, args.sigmoid_scale
    )

    print(f"\n→ Building TDLG ({n_contacts:,} × {n_contacts:,}) ...")
    A = build_tdlg(
        edges, times, contact_weights, sigma_t,
        n_contacts, n_persons, args.max_degree,
    )

    print("\n→ Computing spectral embeddings with eigsh ...")
    e_emb, evals = compute_edge_embeddings(A, args.emb_size)
    del A

    print("\n→ Pooling contact embeddings by user ...")
    n_emb = compute_node_embeddings(e_emb, edges, contact_weights, n_persons)
    del e_emb

    print("\n→ Loading diagnoses ...")
    infected_dict = load_infections()
    labels = build_person_labels(id_to_idx, infected_dict, first_contact_time)

    t_split = float(np.percentile(
        first_contact_time[np.isfinite(first_contact_time)], args.train_ratio * 100
    ))
    labels_temporal = np.zeros(n_persons, dtype=np.int32)
    for dev_id, idx in id_to_idx.items():
        if str(dev_id) in infected_dict:
            diag_ts = infected_dict[str(dev_id)]
            if diag_ts >= first_contact_time[idx]:
                labels_temporal[idx] = 1 if diag_ts <= t_split else 2
    n_known  = int((labels_temporal == 1).sum())
    n_future = int((labels_temporal == 2).sum())
    print(f"  Plot split: {n_known:,} known cases (train) "
          f"| {n_future:,} future cases (test)")

    save_run_config(cfg, run_dir)
    out_path = run_dir / "tdlg_embeddings.pt"
    torch.save({
        "n_emb":              torch.tensor(n_emb, dtype=torch.float32),
        "labels":             torch.tensor(labels, dtype=torch.int32),
        "id_to_idx":          id_to_idx,
        "first_contact_time": torch.tensor(first_contact_time, dtype=torch.float64),
        "emb_size":           args.emb_size,
        "sigma_t":            sigma_t,
        "date_start":         args.date_start,
        "date_end":           args.date_end,
    }, out_path)
    print(f"\n✓ Saved embeddings to {out_path}")
    print(f"  n_emb.shape = {n_emb.shape}")
    print(f"  labels: {labels.sum():,} positives / {n_persons:,} users")

    summary = {
        "date_start":         args.date_start,
        "date_end":           args.date_end,
        "contacts":           int(n_contacts),
        "persons":            int(n_persons),
        "emb_size":           args.emb_size,
        "sigma_t_sec":        float(sigma_t),
        "sigma_t_hours":      round(sigma_t / 3600, 2),
        "max_degree":         args.max_degree,
        "sigmoid_threshold":  args.sigmoid_threshold,
        "infected":           int(labels.sum()),
        "infected_pct":       round(100 * labels.sum() / max(n_persons, 1), 2),
    }
    (run_dir / "embed_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"✓ Summary: {run_dir / 'embed_summary.json'}")

    if not args.no_plot:
        print("\n→ Generating UMAP/t-SNE plot ...")
        save_embedding_plot(n_emb, labels_temporal, run_dir)

    print(f"\n{'='*60}")
    print(f"✓ Done — {run_dir}")
    print(f"  → build_graph.py : --tdlg-run {args.experiment}")
    print(f"{'='*60}")


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
