# Visualize the original graph and its TDLG as interactive PyVis HTML.

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.sparse as sp
from pyvis.network import Network

from epidemic_contact.config import INFECTION_FILE, OUTPUT_DIR

TDLG_DIR = OUTPUT_DIR / "line_graph"

COLOR_INFECTED      = "#E53935"
COLOR_NORMAL        = "#42A5F5"
COLOR_TARGET        = "#FFC107"
COLOR_EDGE          = "#90A4AE"
COLOR_EDGE_INFECTED = "#EF9A9A"

PYVIS_OPTIONS = """
{
    "physics": {
        "forceAtlas2Based": {
            "gravitationalConstant": -50,
            "centralGravity": 0.01,
            "springLength": 100,
            "springConstant": 0.08
        },
        "solver": "forceAtlas2Based",
        "stabilization": {"iterations": 150}
    },
    "interaction": {
        "hover": true,
        "tooltipDelay": 200,
        "hideEdgesOnDrag": true
    },
    "nodes": {"borderWidth": 2, "borderWidthSelected": 4}
}
"""


def load_tdlg():
    tdlg_path = TDLG_DIR / "tdlg_sparse.npz"
    meta_path = TDLG_DIR / "tdlg_meta.npz"
    if not tdlg_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing TDLG files in {TDLG_DIR}.\n"
            "Supply the legacy tdlg_sparse.npz and tdlg_meta.npz files."
        )
    return sp.load_npz(tdlg_path), np.load(meta_path, allow_pickle=True)


def load_infected_ids() -> set:
    df = pd.read_csv(INFECTION_FILE, usecols=["anonymous_id"])
    return set(df["anonymous_id"].astype(str).unique())


def pick_seed(edge_idcs: np.ndarray, node_idx) -> int:
    if node_idx is not None:
        return int(node_idx)
    degree = np.bincount(edge_idcs.ravel())
    return int(np.argmax(degree))


def score_seed(
    seed: int,
    edge_idcs: np.ndarray,
    tdlg: "sp.csr_matrix",
    max_contacts: int,
    max_persons: int,
) -> tuple[int, list]:
    contacts = get_ego_contacts(seed, edge_idcs, max_contacts, max_persons)
    if len(contacts) < 2:
        return 0, contacts
    idx_arr = np.array(contacts, dtype=np.int32)
    sub = tdlg[idx_arr, :][:, idx_arr]
    return int(sub.nnz // 2), contacts


def best_seed(
    edge_idcs: np.ndarray,
    tdlg: "sp.csr_matrix",
    max_contacts: int,
    max_persons: int,
    try_seeds: int,
) -> tuple[int, list]:
    n_nodes = int(edge_idcs.max()) + 1
    degree = np.bincount(edge_idcs.ravel(), minlength=n_nodes)
    candidates = np.where(degree >= 2)[0]
    chosen = np.random.choice(candidates, size=min(try_seeds, len(candidates)), replace=False)

    best_score, best_s, best_contacts = -1, int(chosen[0]), []
    for s in chosen:
        score, contacts = score_seed(int(s), edge_idcs, tdlg, max_contacts, max_persons)
        if score > best_score:
            best_score, best_s, best_contacts = score, int(s), contacts

    print(f"→ Best seed: #{best_s} ({best_score} TDLG edges in the subgraph)")
    return best_s, best_contacts


def get_ego_contacts(
    seed: int,
    edge_idcs: np.ndarray,
    max_contacts: int,
    max_persons: int = 0,
) -> list:
    node_to_edges = defaultdict(list)
    for i, (u, v) in enumerate(edge_idcs):
        node_to_edges[int(u)].append(i)
        node_to_edges[int(v)].append(i)

    neighbors = set()
    for e in node_to_edges[seed]:
        u, v = int(edge_idcs[e, 0]), int(edge_idcs[e, 1])
        neighbors.add(v if u == seed else u)

    if max_persons > 0 and len(neighbors) >= max_persons:
        neighbors = set(list(neighbors)[:max_persons - 1])
    persons = {seed} | neighbors

    selected = []
    seen = set()
    for person in persons:
        for e in node_to_edges[person]:
            if e in seen:
                continue
            u, v = int(edge_idcs[e, 0]), int(edge_idcs[e, 1])
            if int(u) in persons and int(v) in persons:
                selected.append(e)
                seen.add(e)

    return selected[:max_contacts]


def build_g_network(
    contact_idcs: list,
    seed: int,
    edge_idcs: np.ndarray,
    device_ids: np.ndarray,
    durations: np.ndarray,
    infected_ids: set,
) -> Network:
    net = Network(height="900px", width="100%", bgcolor="#1a1a2e",
                  font_color="white", directed=False, notebook=False)
    net.set_options(PYVIS_OPTIONS)

    persons = {}
    for e in contact_idcs:
        for n in [int(edge_idcs[e, 0]), int(edge_idcs[e, 1])]:
            if n not in persons:
                persons[n] = str(device_ids[n])

    for node_idx, did in persons.items():
        is_seed     = node_idx == seed
        is_infected = did in infected_ids
        color = COLOR_TARGET if is_seed else (COLOR_INFECTED if is_infected else COLOR_NORMAL)
        size  = 30 if is_seed else (20 if is_infected else 12)
        status = "POSITIVE" if is_infected else "Negative"
        net.add_node(did, label=did[:8], color=color, size=size,
                     title=f"ID: {did}\nStatus: {status}", shape="dot")

    seen = set()
    for e in contact_idcs:
        u, v   = int(edge_idcs[e, 0]), int(edge_idcs[e, 1])
        du, dv = persons[u], persons[v]
        key    = (min(du, dv), max(du, dv))
        if key in seen:
            continue
        seen.add(key)
        infected = (du in infected_ids) or (dv in infected_ids)
        color = COLOR_EDGE_INFECTED if infected else COLOR_EDGE
        net.add_edge(du, dv, color=color,
                     title=f"Duration: {durations[e]:.0f}s", width=1)
    return net


def build_lg_network(
    contact_idcs: list,
    seed: int,
    edge_idcs: np.ndarray,
    device_ids: np.ndarray,
    durations: np.ndarray,
    weights: np.ndarray,
    infected_edge: np.ndarray,
    tdlg: sp.csr_matrix,
) -> Network:
    net = Network(height="900px", width="100%", bgcolor="#1a1a2e",
                  font_color="white", directed=False, notebook=False)
    net.set_options(PYVIS_OPTIONS)

    seed_contacts = {
        e for e in contact_idcs
        if int(edge_idcs[e, 0]) == seed or int(edge_idcs[e, 1]) == seed
    }

    for e in contact_idcs:
        u, v = int(edge_idcs[e, 0]), int(edge_idcs[e, 1])
        du   = str(device_ids[u])
        dv   = str(device_ids[v])
        w    = float(weights[e])
        dur  = float(durations[e])
        is_seed_contact = e in seed_contacts
        is_infected     = bool(infected_edge[e])

        if is_infected:
            color = COLOR_INFECTED
        elif is_seed_contact:
            color = COLOR_TARGET
        else:
            color = COLOR_NORMAL
        size  = max(8, min(35, 8 + w * 25))
        label = f"{du[-4:]}↔{dv[-4:]}"
        tooltip = (
            f"Contact #{e}\n"
            f"src: {du}\ndst: {dv}\n"
            f"Duration: {dur:.0f}s\n"
            f"Sigmoid weight: {w:.3f}\n"
            f"Positive: {'yes' if is_infected else 'no'}"
        )
        net.add_node(e, label=label, color=color, size=size,
                     title=tooltip, shape="dot")

    idx_arr = np.array(contact_idcs, dtype=np.int32)
    sub = tdlg[idx_arr, :][:, idx_arr].tocoo()

    seen = set()
    for k in range(sub.nnz):
        i_local = int(sub.row[k])
        j_local = int(sub.col[k])
        if i_local >= j_local:
            continue
        ei, ej = contact_idcs[i_local], contact_idcs[j_local]
        key = (ei, ej)
        if key in seen:
            continue
        seen.add(key)
        infected = bool(infected_edge[ei]) or bool(infected_edge[ej])
        color = COLOR_EDGE_INFECTED if infected else COLOR_EDGE
        w = float(sub.data[k])
        net.add_edge(ei, ej, color=color,
                     title=f"TDLG weight: {w:.4f}",
                     width=max(1, w * 6))
    return net


def save_html(net: Network, filename: str, legend_html: str):
    path = OUTPUT_DIR / filename
    net.save_graph(str(path))
    with open(path, "r", encoding="utf-8") as f:
        html = f.read()
    html = html.replace("<body>", f"<body>{legend_html}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"✓ {path.name}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Visualize contact and line graphs from NPZ files"
    )
    p.add_argument("--node-idx", type=int, default=None,
                   help="Central node index (default: highest degree)")
    p.add_argument("--max-contacts", type=int, default=60,
                   help="Maximum number of contacts to display (default: 60)")
    p.add_argument("--max-persons", type=int, default=0,
                   help="Maximum users in the neighborhood (0 for unlimited, default: 0)")
    p.add_argument("--try-seeds", type=int, default=1,
                   help="Try N random seeds and keep the subgraph with the most TDLG edges "
                        "(default: 1, use 50–200 for an illustration)")
    p.add_argument("--seed-random", type=int, default=None,
                   help="NumPy random seed for reproducible sampling")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"\n{'='*50}")
    print("Contact graph and TDLG comparison")
    print(f"{'='*50}")

    tdlg, meta = load_tdlg()
    edge_idcs     = meta["edge_idcs"]
    device_ids    = meta["device_ids"]
    durations     = meta["durations"]
    weights       = meta["weights"]
    infected_edge = meta["infected_edge"]

    print(f"✓ {tdlg.shape[0]:,} contacts, {tdlg.nnz // 2:,} TDLG edges")

    infected_ids = load_infected_ids()
    print(f"✓ {len(infected_ids):,} diagnosed users")

    if args.seed_random is not None:
        np.random.seed(args.seed_random)

    if args.node_idx is not None:
        seed = pick_seed(edge_idcs, args.node_idx)
        contact_idcs = get_ego_contacts(seed, edge_idcs, args.max_contacts, args.max_persons)
        print(f"→ Central node: #{seed} ({str(device_ids[seed])[:20]}...)")
    elif args.try_seeds > 1:
        seed, contact_idcs = best_seed(
            edge_idcs, tdlg, args.max_contacts, args.max_persons, args.try_seeds
        )
    else:
        seed = pick_seed(edge_idcs, None)
        contact_idcs = get_ego_contacts(seed, edge_idcs, args.max_contacts, args.max_persons)
        print(f"→ Central node: #{seed} ({str(device_ids[seed])[:20]}...)")

    n_persons = len({int(n) for e in contact_idcs for n in edge_idcs[e]})
    print(f"→ Subgraph: {n_persons} users, {len(contact_idcs)} contacts\n")

    g_net = build_g_network(contact_idcs, seed, edge_idcs, device_ids,
                             durations, infected_ids)
    save_html(g_net, "before_subgraph.html", """
    <div style="position:fixed;top:10px;left:10px;background:rgba(0,0,0,0.8);
                padding:15px;border-radius:8px;color:white;font-family:Arial;
                z-index:1000;font-size:13px;">
        <b>G — Contact graph</b><br>Nodes = users<br><br>
        <span style="color:#FFC107;">●</span> Central node<br>
        <span style="color:#E53935;">●</span> Positive<br>
        <span style="color:#42A5F5;">●</span> Negative<br>
        <span style="color:#EF9A9A;">—</span> Contact with a positive user<br>
        <span style="color:#90A4AE;">—</span> Other contact
    </div>""")

    lg_net = build_lg_network(contact_idcs, seed, edge_idcs, device_ids,
                               durations, weights, infected_edge, tdlg)
    save_html(lg_net, "after_line_graph.html", """
    <div style="position:fixed;top:10px;left:10px;background:rgba(0,0,0,0.8);
                padding:15px;border-radius:8px;color:white;font-family:Arial;
                z-index:1000;font-size:13px;">
        <b>L(G) — Time-decayed line graph</b><br>
        Nodes = contacts &nbsp;|&nbsp; Size ∝ duration<br>
        Edge width ∝ TDLG weight<br><br>
        <span style="color:#FFC107;">●</span> Contacts of the central node<br>
        <span style="color:#E53935;">●</span> Positive contact<br>
        <span style="color:#42A5F5;">●</span> Negative contact<br>
        <span style="color:#EF9A9A;">—</span> Edge to a positive contact<br>
        <span style="color:#90A4AE;">—</span> Other edge
    </div>""")

    print("\n✓ View through an SSH tunnel:")
    print("  http://localhost:9999/before_subgraph.html")
    print("  http://localhost:9999/after_line_graph.html")


if __name__ == "__main__":
    main()
