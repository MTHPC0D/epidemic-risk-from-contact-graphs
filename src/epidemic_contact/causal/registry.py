# Temporal evaluation experiment registry (P1–P8).
#
# All experiments use protocol P0. Unless specified otherwise, use
# H = 7 days, d_min = 900 s, σ = 2 h, support = 3σ = 6 h, k = 16,
# max_degree = 500, full TDLG weights and a two-layer bidirectional GCN of width 64.

from dataclasses import replace

from epidemic_contact.causal.spec import HORIZON_ALT, Spec

TDLG_MANUAL11 = ("tdlg", "manual11")

# P1 — core comparisons
P1 = [
    Spec("B0", ("manual11",),            "prevalence"),
    Spec("B1", ("manual11",),            "logreg"),
    Spec("B2", ("manual11",),            "lightgbm"),
    Spec("G1", ("manual6",),             "gcn"),
    Spec("G2", ("manual11",),            "gcn"),
    Spec("G3", ("tdlg",),                "gcn"),
    Spec("G4", ("tdlg", "manual6"),      "gcn"),
    Spec("G5", TDLG_MANUAL11,            "gcn"),
    Spec("G6", ("tdlg_shuffled", "manual11"), "gcn"),
    Spec("G7", TDLG_MANUAL11,            "sage"),
    Spec("G8", TDLG_MANUAL11,            "gat"),
]

# P3 — 14-day horizon
P3 = [
    Spec("G2", ("manual11",), "gcn", horizon=HORIZON_ALT),
    Spec("G3", ("tdlg",),     "gcn", horizon=HORIZON_ALT),
    Spec("G5", TDLG_MANUAL11, "gcn", horizon=HORIZON_ALT),
]

# P4 — sensitivity to σ
# Support is 3σ, so changing σ also changes the maximum time gap (3, 6 or 12 hours).
P4 = [
    Spec("G5", TDLG_MANUAL11, "gcn", sigma=3600.0),
    Spec("G5", TDLG_MANUAL11, "gcn", sigma=14400.0),
]

# P5 — five-minute duration filter
P5 = [
    Spec("G2", ("manual11",), "gcn", d_min=300.0),
    Spec("G3", ("tdlg",),     "gcn", d_min=300.0),
    Spec("G5", TDLG_MANUAL11, "gcn", d_min=300.0),
]

# P6 — TDLG ablations
P6 = [
    Spec("G5", TDLG_MANUAL11, "gcn", variant="no_gaussian"),
    Spec("G5", TDLG_MANUAL11, "gcn", variant="no_duration"),
]

# P7 — embedding dimension k
P7 = [
    Spec("G5", TDLG_MANUAL11, "gcn", k=8),
    Spec("G5", TDLG_MANUAL11, "gcn", k=32),
]

# P8 — maximum degree
P8 = [
    Spec("G5", TDLG_MANUAL11, "gcn", max_degree=250),
    Spec("G5", TDLG_MANUAL11, "gcn", max_degree=1000),
]

# NORM — symmetrically normalized adjacency
# In the raw adjacency, 0.1% of nodes account for about 98% of embedding mass.
# Only four of 16 dimensions correlate across snapshots after alignment.
# Test whether D^-1/2 A D^-1/2 improves localization and transfer.
NORM = [
    Spec("G3", ("tdlg",),     "gcn", normalize="sym"),
    Spec("G5", TDLG_MANUAL11, "gcn", normalize="sym"),
]

# Internal diagnostic with unaligned embeddings. Exclude from reported results.
DIAG = [Spec("G5", TDLG_MANUAL11, "gcn", align=False)]

GROUPS = {"P1": P1, "P3": P3, "P4": P4, "P5": P5, "P6": P6, "P7": P7,
          "P8": P8, "NORM": NORM, "DIAG": DIAG}
ALL = P1 + P3 + P4 + P5 + P6 + P7 + P8 + NORM


def resolve(names: list[str] | None) -> list[Spec]:
    """Select experiments by group, name (G5) or complete key."""
    if not names:
        return [replace(spec) for spec in P1]
    out, seen = [], set()
    for n in names:
        if n.upper() == "ALL":
            cand = ALL
        elif n.upper() in GROUPS:
            cand = GROUPS[n.upper()]
        else:
            cand = [s for s in ALL if s.name == n or s.key() == n]
            if not cand:
                raise SystemExit(
                    f"Unknown experiment: {n!r}\n"
                    f"  groups: {', '.join(GROUPS)}\n"
                    f"  names:  {', '.join(sorted({s.name for s in ALL}))}"
                )
        for s in cand:
            if s.key() not in seen:
                seen.add(s.key())
                out.append(replace(s))
    return out


def required_tdlg_configs(specs: list[Spec]) -> list[dict]:
    """List the TDLG configurations required by these experiments."""
    configs = {}
    for spec in specs:
        if not spec.needs_tdlg():
            continue
        key = spec.tdlg_key()
        if key not in configs:
            configs[key] = {
                "key": key,
                "d_min": spec.d_min,
                "obs_days": spec.obs_days,
                "sigma": spec.sigma,
                "variant": spec.variant,
                "max_degree": spec.max_degree,
                "normalize": spec.normalize,
                "k_max_needed": spec.k,
            }
        else:
            configs[key]["k_max_needed"] = max(configs[key]["k_max_needed"], spec.k)
    return list(configs.values())
