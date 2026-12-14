# Build the aggregate contact graph, node features, betweenness and labels.

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from epidemic_contact.config import RUNS_DIR
from epidemic_contact.config_loader import apply_yaml_defaults, load_yaml, save_run_config
from epidemic_contact.data.contacts import encode_nodes, load_all_contacts, sigmoid_weights
from epidemic_contact.data.infections import load_infections

PIPELINE = "gnn"
GNN_DIR = RUNS_DIR / PIPELINE
TDLG_EMBED_DIR = RUNS_DIR / "tdlg_embed"


def load_tdlg_embeddings(
    tdlg_run: str,
    id_to_idx: dict,
    n_nodes: int,
) -> np.ndarray:
    tdlg_path = TDLG_EMBED_DIR / tdlg_run / "tdlg_embeddings.pt"
    if not tdlg_path.exists():
        raise FileNotFoundError(
            f"TDLG embeddings not found at {tdlg_path}\n"
            f"First run:\n"
            f"  uv run python -m epidemic_contact.legacy.tdlg.embed --config configs/tdlg_embed/peak_2020_base.yaml"
        )

    payload    = torch.load(tdlg_path, weights_only=False)
    n_emb_raw  = payload["n_emb"].numpy()
    tdlg_id2idx = payload["id_to_idx"]
    emb_size   = n_emb_raw.shape[1]

    aligned = np.zeros((n_nodes, emb_size), dtype=np.float32)
    n_matched = 0
    for dev_id, gnn_idx in id_to_idx.items():
        tdlg_idx = tdlg_id2idx.get(str(dev_id))
        if tdlg_idx is None:
            tdlg_idx = tdlg_id2idx.get(dev_id)
        if tdlg_idx is not None and tdlg_idx < len(n_emb_raw):
            aligned[gnn_idx] = n_emb_raw[tdlg_idx]
            n_matched += 1

    print(f"✓ Loaded TDLG embeddings for {n_matched:,}/{n_nodes:,} nodes "
          f"(emb_size={emb_size})")
    if n_matched < n_nodes * 0.5:
        print("⚠  Fewer than 50% of nodes match. Check that the GNN and TDLG runs "
              "cover the same dates.")
    return aligned


def get_run_dir(experiment: str) -> Path:
    run_dir = GNN_DIR / experiment
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def aggregate_contacts(df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    agg = (
        df.groupby(["src_idx", "dst_idx"], sort=False)
        .agg(
            n_contacts=("o_s", "count"),
            total_duration=("contact_duration_sec", "sum"),
            max_weight=("weight", "max"),
        )
        .reset_index()
    )

    def _norm(s: pd.Series) -> np.ndarray:
        mn, mx = s.min(), s.max()
        return ((s - mn) / (mx - mn + 1e-8)).to_numpy(dtype=np.float32)

    edge_index = torch.tensor(
        np.stack([
            agg["src_idx"].to_numpy(dtype=np.int64),
            agg["dst_idx"].to_numpy(dtype=np.int64),
        ]),
        dtype=torch.long,
    )
    edge_attr = torch.tensor(
        np.column_stack([
            _norm(agg["n_contacts"]),
            _norm(agg["total_duration"]),
            agg["max_weight"].to_numpy(dtype=np.float32),
        ]),
        dtype=torch.float32,
    )

    print(f"✓ Aggregated {len(df):,} contacts into {edge_index.shape[1]:,} unique pairs")
    return edge_index, edge_attr


def compute_node_features(
    df: pd.DataFrame,
    edge_index: torch.Tensor,
    n_nodes: int,
) -> tuple[np.ndarray, np.ndarray]:
    srcs  = df["src_idx"].to_numpy(dtype=np.int32)
    dsts  = df["dst_idx"].to_numpy(dtype=np.int32)
    durs  = df["contact_duration_sec"].to_numpy(dtype=np.float64)
    times = df["o_s"].to_numpy(dtype=np.float64)

    def _norm(a: np.ndarray) -> np.ndarray:
        mn, mx = a.min(), a.max()
        return ((a - mn) / (mx - mn + 1e-8)).astype(np.float32)

    n_contacts = (
        np.bincount(srcs, minlength=n_nodes)
        + np.bincount(dsts, minlength=n_nodes)
    ).astype(np.float32)

    total_dur = (
        np.bincount(srcs, weights=durs, minlength=n_nodes)
        + np.bincount(dsts, weights=durs, minlength=n_nodes)
    ).astype(np.float32)

    t_min = np.full(n_nodes, np.inf, dtype=np.float64)
    t_src = df.groupby("src_idx")["o_s"].min()
    t_dst = df.groupby("dst_idx")["o_s"].min()
    np.minimum.at(t_min, t_src.index.to_numpy(), t_src.values)
    np.minimum.at(t_min, t_dst.index.to_numpy(), t_dst.values)
    t_min[t_min == np.inf] = times.min()

    src_agg = edge_index[0].numpy()
    dst_agg = edge_index[1].numpy()
    degree = (
        np.bincount(src_agg, minlength=n_nodes)
        + np.bincount(dst_agg, minlength=n_nodes)
    ).astype(np.float32)

    max_dur = np.zeros(n_nodes, dtype=np.float64)
    np.maximum.at(max_dur, srcs, durs)
    np.maximum.at(max_dur, dsts, durs)

    days = (times // 86400).astype(np.int32)
    days_df = pd.concat([
        pd.DataFrame({"node": srcs, "day": days}),
        pd.DataFrame({"node": dsts, "day": days}),
    ]).drop_duplicates()
    n_distinct_days = (
        days_df.groupby("node")["day"]
        .count()
        .reindex(range(n_nodes), fill_value=0)
        .to_numpy(dtype=np.float32)
    )

    times_df = pd.concat([
        pd.DataFrame({"node": srcs, "t": times}),
        pd.DataFrame({"node": dsts, "t": times}),
    ])
    regularity = (
        times_df.groupby("node")["t"]
        .std()
        .reindex(range(n_nodes), fill_value=0.0)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )

    sum_sq_dur = (
        np.bincount(srcs, weights=durs ** 2, minlength=n_nodes)
        + np.bincount(dsts, weights=durs ** 2, minlength=n_nodes)
    )
    mean_dur = total_dur / np.maximum(n_contacts, 1)
    var_dur  = sum_sq_dur / np.maximum(n_contacts, 1) - mean_dur ** 2
    std_dur  = np.sqrt(np.maximum(var_dur, 0.0))
    contact_cv = (std_dur / (mean_dur + 1e-8)).astype(np.float32)

    feats = np.column_stack([
        _norm(degree),
        _norm(n_contacts),
        _norm(total_dur),
        _norm(t_min.astype(np.float32)),
        _norm(max_dur.astype(np.float32)),
        _norm(n_distinct_days),
        _norm(regularity),
        _norm(contact_cv),
    ])

    return feats, t_min


def compute_causal_exposure(
    df: pd.DataFrame,
    id_to_idx: dict,
    infected_ids: dict,
    n_nodes: int,
) -> np.ndarray:
    diag_time = np.full(n_nodes, np.inf, dtype=np.float64)
    for dev_id, idx in id_to_idx.items():
        if str(dev_id) in infected_ids:
            diag_time[idx] = infected_ids[str(dev_id)]

    srcs  = df["src_idx"].to_numpy(dtype=np.int64)
    dsts  = df["dst_idx"].to_numpy(dtype=np.int64)
    times = df["o_s"].to_numpy(dtype=np.float64)

    exposed_by_src = (diag_time[srcs] <= times).astype(np.float32)
    exposed_by_dst = (diag_time[dsts] <= times).astype(np.float32)

    n_exposed = (
        np.bincount(dsts, weights=exposed_by_src, minlength=n_nodes)
        + np.bincount(srcs, weights=exposed_by_dst, minlength=n_nodes)
    ).astype(np.float32)

    n_nonzero = int((n_exposed > 0).sum())
    print(f"✓ Exposure: {n_nonzero:,} nodes had at least one diagnosed neighbor "
          f"({100 * n_nonzero / max(n_nodes, 1):.2f}%)")
    return n_exposed


def compute_betweenness(
    edge_index: torch.Tensor,
    n_nodes: int,
    n_samples: int,
) -> np.ndarray:
    if n_samples == 0:
        print("⚠  bc-samples=0 disables betweenness. Setting the feature to zero.")
        return np.zeros(n_nodes, dtype=np.float32)

    try:
        import networkit as nk
    except ImportError:
        print("⚠  NetworKit unavailable. Setting betweenness to zero.")
        print("   Install the networkit package to enable this feature.")
        return np.zeros(n_nodes, dtype=np.float32)

    src = edge_index[0].numpy()
    dst = edge_index[1].numpy()
    n_edges = len(src)

    print(f"→ Writing the graph for NetworKit ({n_nodes:,} nodes, {n_edges:,} edges)...")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".edges", delete=False) as f:
        fname = f.name
        edge_df = pd.DataFrame({"src": src, "dst": dst})
        edge_df.to_csv(f, sep="\t", header=False, index=False)

    print("→ Loading the graph in NetworKit...")
    g = nk.readGraph(fname, nk.Format.EdgeListTabZero, directed=True)
    Path(fname).unlink()

    n_samples = min(n_samples, g.numberOfNodes())
    print(f"→ EstimateBetweenness (n_samples={n_samples}, parallel=True)...")
    btwn = nk.centrality.EstimateBetweenness(
        g, nSamples=n_samples, normalized=True, parallel=True
    )
    btwn.run()

    scores = np.array(btwn.scores(), dtype=np.float32)

    if len(scores) < n_nodes:
        full = np.zeros(n_nodes, dtype=np.float32)
        full[:len(scores)] = scores
        scores = full

    mn, mx = scores.min(), scores.max()
    scores = (scores - mn) / (mx - mn + 1e-8)

    print(f"✓ Betweenness : max={scores.max():.4f}  mean={scores.mean():.6f}  "
          f"p99={np.percentile(scores, 99):.4f}")
    return scores


def build_node_labels(
    id_to_idx: dict,
    infected_ids: dict,
    first_t: np.ndarray,
) -> np.ndarray:
    n_nodes = len(id_to_idx)
    labels  = np.zeros(n_nodes, dtype=np.int32)
    n_causal = 0
    n_static = 0

    for dev_id, idx in id_to_idx.items():
        if str(dev_id) in infected_ids:
            n_static += 1
            if infected_ids[str(dev_id)] >= first_t[idx]:
                labels[idx] = 1
                n_causal += 1

    print(f"✓ {n_causal:,} nodes labeled positive after first contact ({n_static:,} with static labels)")
    return labels


def save_outputs(data: Data, params: dict, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "graph_pyg.pt"
    torch.save(data, out_path)

    n_nodes   = data.num_nodes
    n_edges   = data.edge_index.shape[1]
    n_inf     = int(data.y.sum().item())

    tdlg_run = params.get("tdlg_run", None)
    summary = {
        "n_nodes":        n_nodes,
        "n_edges":        n_edges,
        "node_features":  int(data.x.shape[1]),
        "edge_features":  int(data.edge_attr.shape[1]),
        "tdlg_run":       tdlg_run,
        "infected_nodes": n_inf,
        "infected_pct":   round(100 * n_inf / max(n_nodes, 1), 4),
        "params":         params,
    }
    print("\n" + json.dumps(summary, indent=2))
    (run_dir / "graph_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n✓ Saved PyG graph to {out_path}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Build the aggregate contact graph and estimate betweenness for GNN training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
  uv run python -m epidemic_contact.legacy.gnn.build_graph --config configs/gnn/peak_2020_base.yaml
  uv run python -m epidemic_contact.legacy.gnn.build_graph --experiment peak_2020_base --date-start 2020-04-05 --date-end 2020-04-20
  uv run python -m epidemic_contact.legacy.gnn.build_graph --config configs/gnn/peak_2020_tdlg.yaml
""",
    )
    p.add_argument("--config",            type=str,   default=None, metavar="YAML",
                   help="YAML configuration file (configs/gnn/*.yaml)")
    p.add_argument("--experiment",        type=str,   default=None, metavar="NAME",
                   help="Experiment name for output/runs/gnn/<name>/")
    p.add_argument("--date-start",        type=str,   default=None, metavar="YYYY-MM-DD")
    p.add_argument("--date-end",          type=str,   default=None, metavar="YYYY-MM-DD")
    p.add_argument("--sigmoid-threshold", type=float, default=900.0)
    p.add_argument("--sigmoid-scale",     type=float, default=300.0)
    p.add_argument("--min-duration",      type=float, default=0.0,
                   help="Minimum contact duration in seconds (0 disables filtering)")
    p.add_argument("--bc-samples",        type=int,   default=500)
    p.add_argument("--tdlg-run",          type=str,   default=None, metavar="EXPERIMENT",
                   help="TDLG experiment name under output/runs/tdlg_embed/. "
                        "Supply it to concatenate TDLG embeddings with handcrafted features.")

    pre, _ = p.parse_known_args()
    if pre.config:
        apply_yaml_defaults(p, pre.config)

    return p.parse_args()


def run(args: "argparse.Namespace") -> None:
    if not args.experiment:
        raise ValueError(
            "An experiment name is required.\n"
            "  Config: --config configs/gnn/peak_2020_base.yaml\n"
            "  CLI:    --experiment peak_2020_base --date-start ... --date-end ..."
        )

    cfg = load_yaml(args.config) if args.config else {}

    params = {
        "experiment":          args.experiment,
        "date_start":          args.date_start or "(all)",
        "date_end":            args.date_end   or "(all)",
        "sigmoid_threshold_s": args.sigmoid_threshold,
        "sigmoid_scale_s":     args.sigmoid_scale,
        "min_duration_s":      args.min_duration,
        "bc_samples":          args.bc_samples,
        "tdlg_run":            args.tdlg_run,
    }

    print(f"\n{'='*55}")
    print("Contact graph construction and betweenness estimation")
    print(f"Experiment: {args.experiment}")
    print(f"{'='*55}")
    for k, v in params.items():
        print(f"  {k}: {v}")
    print()

    df = load_all_contacts(args.date_start, args.date_end)
    if args.min_duration > 0:
        n_before = len(df)
        df = df[df["contact_duration_sec"] >= args.min_duration].reset_index(drop=True)
        print(f"  Hard cutoff ≥ {args.min_duration:.0f}s : {n_before:,} → {len(df):,} contacts "
              f"(−{n_before - len(df):,})")
    edge_idcs, id_to_idx = encode_nodes(df)
    n_nodes = len(id_to_idx)

    durations = df["contact_duration_sec"].to_numpy(dtype=np.float64)
    weights   = sigmoid_weights(durations, args.sigmoid_threshold, args.sigmoid_scale)

    df["src_idx"] = edge_idcs[:, 0]
    df["dst_idx"] = edge_idcs[:, 1]
    df["weight"]  = weights

    print("\n→ Aggregating contacts by endpoint pair (src, dst)...")
    edge_index, edge_attr = aggregate_contacts(df)

    print("\n→ Computing node features...")
    node_feats, first_t = compute_node_features(df, edge_index, n_nodes)

    print("\n→ Loading diagnoses...")
    infected_ids = load_infections()

    print("\n→ Computing the causal exposure feature...")
    exposure = compute_causal_exposure(df, id_to_idx, infected_ids, n_nodes)

    print("\n→ Betweenness centrality approx. (networkit)...")
    bc = compute_betweenness(edge_index, n_nodes, args.bc_samples)

    diag_time = np.full(n_nodes, np.inf, dtype=np.float64)
    for dev_id, idx in id_to_idx.items():
        if str(dev_id) in infected_ids:
            diag_time[idx] = infected_ids[str(dev_id)]

    srcs_arr  = df["src_idx"].to_numpy(dtype=np.int64)
    dsts_arr  = df["dst_idx"].to_numpy(dtype=np.int64)
    times_arr = df["o_s"].to_numpy(dtype=np.float64)
    causal_src = (diag_time[srcs_arr] <= times_arr).astype(np.float32)
    causal_dst = (diag_time[dsts_arr] <= times_arr).astype(np.float32)
    infected_nb_count = (
        np.bincount(dsts_arr, weights=causal_src, minlength=n_nodes)
        + np.bincount(srcs_arr, weights=causal_dst, minlength=n_nodes)
    ).astype(np.float32)
    src_agg = edge_index[0].numpy()
    dst_agg = edge_index[1].numpy()
    degree_arr = (
        np.bincount(src_agg, minlength=n_nodes)
        + np.bincount(dst_agg, minlength=n_nodes)
    ).astype(np.float32)
    neighborhood_inf_rate = infected_nb_count / np.maximum(degree_arr, 1)

    def _norm(a: np.ndarray) -> np.ndarray:
        mn, mx = a.min(), a.max()
        return ((a - mn) / (mx - mn + 1e-8)).astype(np.float32)

    manual_feats = np.column_stack([
        node_feats,
        bc,
        _norm(exposure),
        _norm(neighborhood_inf_rate),
    ])

    if args.tdlg_run:
        print(f"\n→ Loading TDLG embeddings (run: {args.tdlg_run}) ...")
        tdlg_emb = load_tdlg_embeddings(args.tdlg_run, id_to_idx, n_nodes)
        x = np.concatenate([tdlg_emb, manual_feats], axis=1)
        print(f"✓ Final feature dimension: {x.shape[1]} "
              f"({tdlg_emb.shape[1]} TDLG + 11 handcrafted)")
    else:
        x = manual_feats
        print(f"✓ Final feature dimension: {x.shape[1]} (11 handcrafted, no TDLG)")

    print("\n→ Constructing labels from diagnosis dates...")
    labels = build_node_labels(id_to_idx, infected_ids, first_t)

    data = Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor(labels, dtype=torch.long),
        first_contact_time=torch.tensor(first_t, dtype=torch.float64),
        num_nodes=n_nodes,
    )

    run_dir = get_run_dir(args.experiment)
    save_run_config(cfg, run_dir)
    save_outputs(data, params, run_dir)

    print(f"\n→ Train with: uv run python -m epidemic_contact.legacy.gnn.train --run {args.experiment}")


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
