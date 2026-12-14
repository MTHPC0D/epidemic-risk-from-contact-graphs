# Illustrate the transformation from a contact graph G to its line graph L(G).

import numpy as np

from epidemic_contact.config import OUTPUT_DIR

OUT = OUTPUT_DIR / "report" / "figures" / "illustration_tdlg.png"

C_HEALTHY  = "#4878CF"
C_INFECTED = "#C44E52"
C_EDGE_G   = "#666666"
C_EDGE_W   = "#333333"
C_EDGE_L   = "#aaaaaa"

contacts = [
    ("c1", "A", "B", 1),
    ("c2", "B", "C", 2),
    ("c3", "A", "C", 3),
    ("c4", "C", "D", 4),
    ("c5", "A", "D", 8),
]
infected_persons = {"D"}
SIGMA_T, WINDOW = 2, 6

def tdlg_w(ci, cj):
    _, si, di, hi = ci
    _, sj, dj, hj = cj
    if not ({si, di} & {sj, dj}):
        return 0.0
    dt = abs(hi - hj)
    return float(np.exp(-(dt**2) / (4 * SIGMA_T**2))) if dt <= WINDOW else 0.0


def main() -> None:
    import matplotlib
    matplotlib.rcParams.update({
        "font.family":     "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size":       9,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.spines.left":   False,
        "axes.spines.bottom": False,
        "text.usetex":        False,
    })

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    OUT.parent.mkdir(parents=True, exist_ok=True)

    tdlg_edges = [
        (ci[0], cj[0], tdlg_w(ci, cj))
        for i, ci in enumerate(contacts)
        for cj in contacts[i+1:]
        if tdlg_w(ci, cj) > 0
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), facecolor="white")
    fig.subplots_adjust(wspace=0.0)

    XLIM = (-0.25, 1.25)
    YLIM = (-0.22, 1.18)
    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        ax.axis("off")
        ax.set_xlim(*XLIM)
        ax.set_ylim(*YLIM)

    NODE_R   = 0.082
    FONT_NODE = 11
    FONT_ANN  = 8
    FONT_TITLE = 11

    ax1.set_title(r"(a)  $G$ — contact graph",
                  fontsize=FONT_TITLE, fontweight="bold", loc="center", pad=12)

    pos_g = {
        "A": (0.10, 0.50),
        "B": (0.50, 0.93),
        "C": (0.90, 0.50),
        "D": (0.50, 0.07),
    }

    edges_g = [("A","B"), ("B","C"), ("A","C"), ("C","D"), ("A","D")]
    for u, v in edges_g:
        x1e, y1e = pos_g[u]; x2e, y2e = pos_g[v]
        ax1.plot([x1e, x2e], [y1e, y2e], color=C_EDGE_G,
                 lw=1.5, zorder=1, solid_capstyle="round")

    edge_label_cfg = {
        ("A","B"): (-0.13,  0.00, r"$c_1$  $t\!=\!1\,$h"),
        ("B","C"): ( 0.13,  0.00, r"$c_2$  $t\!=\!2\,$h"),
        ("A","C"): ( 0.00, -0.12, r"$c_3$  $t\!=\!3\,$h"),
        ("C","D"): ( 0.13,  0.00, r"$c_4$  $t\!=\!4\,$h"),
        ("A","D"): (-0.13,  0.00, r"$c_5$  $t\!=\!8\,$h"),
    }
    for (u, v), (dx, dy, label) in edge_label_cfg.items():
        mx = (pos_g[u][0] + pos_g[v][0]) / 2 + dx
        my = (pos_g[u][1] + pos_g[v][1]) / 2 + dy
        ax1.text(mx, my, label, ha="center", va="center",
                 fontsize=FONT_ANN, color="#333333")

    for name, (x, y) in pos_g.items():
        col = C_INFECTED if name in infected_persons else C_HEALTHY
        ax1.add_patch(plt.Circle((x, y), NODE_R, color=col,
                                  zorder=3, ec="white", lw=1.8))
        ax1.text(x, y, name, ha="center", va="center",
                 fontsize=FONT_NODE, fontweight="bold", color="white", zorder=4)

    legend_g = [
        Line2D([0],[0], marker="o", color="w", markerfacecolor=C_HEALTHY,
               markersize=10, label="Negative user"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor=C_INFECTED,
               markersize=10, label="Positive user"),
        Line2D([0],[0], color=C_EDGE_G, lw=1.5, label="Contact"),
    ]
    ax1.legend(handles=legend_g, loc="lower right", fontsize=8,
               framealpha=0.95, edgecolor="#cccccc", handlelength=1.4,
               borderpad=0.7, labelspacing=0.4)

    ax2.set_title(r"(b)  $\mathcal{L}(G)$ — time-decayed line graph ($\sigma_t\!=\!2\,$h)",
                  fontsize=FONT_TITLE, fontweight="bold", loc="center", pad=12)

    pos_lg = {
        "c1": (0.10, 0.88),
        "c2": (0.90, 0.88),
        "c3": (0.50, 0.50),
        "c4": (0.90, 0.12),
        "c5": (0.10, 0.12),
    }

    w_max = max(w for _, _, w in tdlg_edges)
    for ci, cj, w in tdlg_edges:
        x1e, y1e = pos_lg[ci]; x2e, y2e = pos_lg[cj]
        lw    = 1.0 + 3.5 * (w / w_max)
        alpha = 0.35 + 0.65 * (w / w_max)
        col   = C_EDGE_W if w > 0.6 else C_EDGE_L
        ax2.plot([x1e, x2e], [y1e, y2e], color=col, lw=lw,
                 alpha=alpha, zorder=1, solid_capstyle="round")

    for cid, s, d, h in contacts:
        x, y = pos_lg[cid]
        infected_c = (s in infected_persons or d in infected_persons)
        col = C_INFECTED if infected_c else C_HEALTHY
        ax2.add_patch(plt.Circle((x, y), NODE_R, color=col,
                                  zorder=3, ec="white", lw=1.8))
        ax2.text(x, y, cid, ha="center", va="center",
                 fontsize=9, fontweight="bold", color="white", zorder=4)

    ann_cfg = {
        "c1": dict(xy=( 0.10,  0.88), dx= 0.00, dy=+0.14, ha="center", va="bottom"),
        "c2": dict(xy=( 0.90,  0.88), dx= 0.00, dy=+0.14, ha="center", va="bottom"),
        "c3": dict(xy=( 0.50,  0.50), dx=+0.15, dy= 0.00, ha="left",   va="center"),
        "c4": dict(xy=( 0.90,  0.12), dx= 0.00, dy=-0.14, ha="center", va="top"),
        "c5": dict(xy=( 0.10,  0.12), dx= 0.00, dy=-0.14, ha="center", va="top"),
    }
    ann_labels = {
        "c1": r"$c_1$: A↔B,  $t\!=\!1\,$h",
        "c2": r"$c_2$: B↔C,  $t\!=\!2\,$h",
        "c3": r"$c_3$: A↔C,  $t\!=\!3\,$h",
        "c4": r"$c_4$: C↔D,  $t\!=\!4\,$h",
        "c5": r"$c_5$: A↔D,  $t\!=\!8\,$h",
    }
    for cid, cfg in ann_cfg.items():
        ax2.text(cfg["xy"][0] + cfg["dx"],
                 cfg["xy"][1] + cfg["dy"],
                 ann_labels[cid],
                 ha=cfg["ha"], va=cfg["va"],
                 fontsize=FONT_ANN, color="#333333")

    ax2.text(0.50, -0.14,
             r"$c_1$–$c_5$ unlinked: $\Delta t = 7\,$h $> 6\,$h (outside $3\sigma_t$)",
             ha="center", va="top", fontsize=7.5, color="#888888", style="italic")

    legend_lg = [
        Line2D([0],[0], marker="o", color="w", markerfacecolor=C_HEALTHY,
               markersize=10, label="Contact between negative users"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor=C_INFECTED,
               markersize=10, label="Contact involving a positive user"),
        Line2D([0],[0], color=C_EDGE_W, lw=2.5,
               label=r"TDLG edge (width $\propto$ weight)"),
    ]
    ax2.legend(handles=legend_lg, loc="lower right", fontsize=8,
               framealpha=0.95, edgecolor="#cccccc", handlelength=1.4,
               borderpad=0.7, labelspacing=0.4)

    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"✓ {OUT}")


if __name__ == "__main__":
    main()
