# Epidemic Risk Prediction from Temporal Contact Graphs

[Mathieu Gilles](https://github.com/MTHPC0D) and [Zaher Moussawel](https://github.com/zaherM77) · SAMOVAR, Télécom SudParis, Institut Polytechnique de Paris

Predicting future COVID-19 reports from temporal contact networks using graph neural networks, exposure baselines and time-decayed line graphs.

Can the timing of contacts help identify which users will report COVID-19 in the next seven days? We study contacts inferred from GPS co-location in the *Perú en tus manos* dataset and compare the models with conventional classifiers.

The central experiment asks what a **time-decayed line graph (TDLG)** adds to features such as contact count and duration. In the user graph, a person is a node and a contact is an edge. In the line graph, each contact becomes a node. Two events can be connected when they share a person and occur close together. The model pools those event representations back into one vector per person.

Start with [the temporal evaluation](docs/experiments.md) for new experiments. The code uses **diagnosis** as shorthand for a dated report in the registry. The [data publication](https://doi.org/10.1038/s41598-026-51160-3) describes self-reported dates. The exact infection time is unknown. Here, *causal* describes which information was available at a cutoff. The evaluation measures predictive performance.

| Goal | Start here |
|---|---|
| Try the pipeline without the study data | [Preview a comparison](#preview-the-experiments) or [run the CPU tests](#run-a-synthetic-test) |
| Use the study archives | [Environment, input schema and first fold](docs/data.md) |
| Reproduce or extend a comparison | [Protocol and model catalogue](docs/experiments.md) · [YAML grids](configs/README.md) |
| Inspect a completed run | [Results and metrics](docs/data.md#read-the-results) · [Artifacts and cache reuse](docs/experiments.md#reports-and-artifacts) |
| Rerun an earlier experiment | [Historical pipelines and command migration](docs/legacy.md) |

## Preview the experiments

Python 3.10 is enough for the preview. Clone the repository or download the [source ZIP](https://github.com/MTHPC0D/epidemic-risk-from-contact-graphs/archive/refs/heads/main.zip). If you downloaded the ZIP, extract it, open a terminal in the folder containing `pyproject.toml` and run the last command below. The study archives are distributed [separately](docs/data.md).

```bash
git clone https://github.com/MTHPC0D/epidemic-risk-from-contact-graphs.git
cd epidemic-risk-from-contact-graphs
python src/causal/run_all.py --groups P1 --plan
```

On a fresh checkout the planner reports **7 missing snapshots**, one TDLG configuration covering those snapshots and **275 model runs** (11 specifications × 5 folds × 5 seeds). It checks for cached inputs and exits before building graphs or training. The run count represents the requested grid, including any completed runs.

## Run a synthetic test

You can check the pipeline on a laptop without the study archives, a GPU or the full training environment. Install [uv](https://docs.astral.sh/uv/) and run this command with Python 3.10 available.

```bash
uv run --isolated --locked --only-group test --python 3.10 python -m unittest discover -s tests -v
```

The [tests](tests/) create two small ZIP archives in a temporary directory, build a Parquet cache and two snapshots, evaluate the exposure baseline, and read the generated report. They also check time boundaries, embedding alignment, plan selection, run manifests and compatibility with archived metrics. A successful run ends in `OK`.

## Use the study data

Follow the [setup guide](docs/data.md) to install the Linux training dependencies, point the loaders at your archives and build the contact cache. First run the P2 exposure baseline. It uses two snapshots and requires no model training.

```bash
uv run epidemic-contact --config configs/causal/exposure.yaml --plan
uv run epidemic-contact --config configs/causal/exposure.yaml
uv run python -m epidemic_contact.causal.report --topk P2_exposure_H7_dmin900
```

Compare average precision (AP) with the prevalence in the same test cohort. A full P1 run compares the handcrafted GCN (G2) with TDLG alone (G3), their combination (G5) and a shuffled control (G6), alongside seven other models. Check the [fold dates and assumptions](docs/experiments.md#what-one-fold-measures) before interpreting differences.

## Find the code

The installable Python package is [epidemic_contact](src/epidemic_contact/). Use `uv run epidemic-contact` to launch a comparison and `uv run python -m epidemic_contact.causal.<module>` for individual stages.

| Location | Responsibility |
|---|---|
| [causal/](src/epidemic_contact/causal/) | Temporal protocol, experiment registry, snapshots, embeddings, training, checks and reports |
| [data/](src/epidemic_contact/data/) and [config.py](src/epidemic_contact/config.py) | Loaders, caches and directory settings |
| [models/](src/epidemic_contact/models/) | Shared GNN architecture |
| [explore/](src/epidemic_contact/explore/) | Descriptive analyses and plots |
| [legacy/](src/epidemic_contact/legacy/) | Earlier experiments kept for replication |
| [configs/](configs/) · [tests/](tests/) · [scripts/](scripts/) | Experiment selections, regression tests and operational utilities |

The [contribution guide](CONTRIBUTING.md) explains how to add a comparison. Keep data and generated files local. The default output root is `output/`. Use a separate `SAMOVAR_OUTPUT_DIR` for each data version.

## Citation and references

See [CITATION.cff](CITATION.cff) for software citation metadata. Record the release, commit or SHA-256 checksum of the source archive alongside your results.

- Chanpuriya et al. (2022). *Direct Embedding of Temporal Network Edges via Time-Decayed Line Graphs*. [arXiv:2210.00032](https://arxiv.org/abs/2210.00032).
- Li et al. (2026). [*Assessing the usefulness of digital contact tracing using real-world contact data*](https://doi.org/10.1038/s41598-026-51160-3). Scientific Reports.
