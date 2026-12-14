# Exploration and historical experiments

Use [the temporal protocol](experiments.md) for new prediction comparisons. The earlier single-graph analysis includes some contacts that occur after prediction cutoffs. Comparisons across these protocols would confound model changes with differences in available information.

## Moving existing scripts

Use the [training environment](data.md) and run modules from the checkout root. The `python src/causal/<command>.py` launchers still forward to the temporal package. For new Python code, import from `epidemic_contact`. Older scripts that imported `src.*` or ran historical files by path need to switch to the new modules.

| Previous location | Current module or command |
|---|---|
| `src/causal/run_all.py` | `uv run epidemic-contact` |
| `src/causal/report.py` | `uv run python -m epidemic_contact.causal.report` |
| `src/data/` | [epidemic_contact.data](../src/epidemic_contact/data/) |
| `src/explore/` | [epidemic_contact.explore](../src/epidemic_contact/explore/) |
| `src/gnn/` and `src/tdlg/` | [legacy.gnn](../src/epidemic_contact/legacy/gnn/) and [legacy.tdlg](../src/epidemic_contact/legacy/tdlg/) |
| `src/optimize_tdlg.py` | `uv run python -m epidemic_contact.legacy.optimize_tdlg` |
| `src/causal/status.sh` | [scripts/status.sh](../scripts/status.sh) |

The shared `InfectionGNN` model lives in [models/gnn.py](../src/epidemic_contact/models/gnn.py). The other historical packages under [legacy/](../src/epidemic_contact/legacy/) cover spectral analysis (`svd`), temporal GNNs (`tgnn`), anomaly detection (`anomaly`), classifiers (`baseline`) and evaluation (`metrics`). Their [configuration files](../configs/README.md) keep their original paths.

## Running older experiments

To inspect contact activity, run the exploratory script. To reproduce a historical static GNN experiment, build the graph before training with the same configuration.

```bash
uv run python -m epidemic_contact.explore.data_viz --config configs/explore/april_2020.yaml
uv run python -m epidemic_contact.legacy.gnn.build_graph --config configs/gnn/peak_2020_base.yaml
uv run python -m epidemic_contact.legacy.gnn.train --config configs/gnn/peak_2020_base.yaml
```

For the older TDLG experiment, the embedding name in the GNN configuration must match the embedding run. Both files below use a 900-second minimum duration.

```bash
uv run python -m epidemic_contact.legacy.tdlg.embed --config configs/tdlg_embed/2020_apr5_jun5_cut900.yaml
uv run python -m epidemic_contact.legacy.gnn.build_graph --config configs/gnn/2020_apr5_jun5_cut900_tdlg.yaml
uv run python -m epidemic_contact.legacy.gnn.train --config configs/gnn/2020_apr5_jun5_cut900_tdlg.yaml
```
