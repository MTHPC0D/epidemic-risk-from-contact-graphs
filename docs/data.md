# Training environment and study data

[Overview](../README.md) · [Temporal protocol](experiments.md) · [Experiment grids](../configs/README.md)

Use the [synthetic test](../README.md#run-a-synthetic-test) to exercise the exposure workflow without the study archives. To work with the study, run the commands below from the repository root in the same shell.

## 1. Set up the training environment

The [project configuration](../pyproject.toml) and [lockfile](../uv.lock) target **Linux x86-64 and CPython 3.10**. The PyTorch Geometric extensions are Linux wheels built for PyTorch 2.5 and CUDA 12.1. On Windows, use a matching Linux environment for the full workflow. The preview and synthetic tests run on native Windows too.

```bash
uv sync --locked --python 3.10
uv run python -c "import torch, torch_geometric; print(torch.__version__, torch.cuda.is_available())"
```

The last value reports GPU availability. `--cpu` selects CPU training in the causal runner. It still uses the dependencies in the Linux lockfile. Plan memory before launching a full run. Individual TDLG builds on the study data used 20–30 GB of RAM at peak. The contact loader also concatenates all input archives in memory before filtering by date.

## 2. Point the loader at the archives

The source archive contains code and synthetic tests. Li et al. describe the [study data](https://doi.org/10.5281/zenodo.15690187) and its [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/) in their [data availability statement](https://www.nature.com/articles/s41598-026-51160-3#data-availability). These terms apply to the dataset. Record the data version you use and cite its authors.

Obtain the H3 resolution 10 archives separately. Check the filenames against the patterns below. Keep them compressed. Each ZIP must contain one CSV, with matching user identifiers across files.

| File in the data directory | Required columns | Meaning |
|---|---|---|
| `part-*_contact_h3_10.zip` (all parts) | `src_device_id`, `dst_device_id`, `o_s`, `contact_duration_sec` | Two device identifiers, ISO 8601 start time and duration in seconds |
| `covid_infected_date_anonymized_h3_10.zip` | `anonymous_id`, `date` | Anonymized identifier and self-reported date used as the model target |

[Path settings](../src/epidemic_contact/config.py) default to `data/` for inputs and `output/` for generated files in the project root. Set the variables before running Python if you use other directories. For example, in a Linux shell with the archives in `~/datasets/peru`, run the following.

```bash
export SAMOVAR_DATA_DIR="$HOME/datasets/peru"
export SAMOVAR_OUTPUT_DIR="$PWD/output"
# Optional label for the run manifest. Replace with your dataset version.
export SAMOVAR_DATA_VERSION="study-v1"
uv run python -m epidemic_contact.causal.prepare_data
```

The preparation command checks for the archives, reads the diagnosis registry and prepares `output/cache/contacts_2020-04-05_2020-06-05.parquet`. Dates are interpreted in UTC. The loader includes both calendar endpoints of the cache window. Each experiment then applies its own cutoff.

**Use a separate output directory for each dataset version.** The contact cache checks dates and file modification times. Existing snapshots and predictions are reused by path. Keep raw archives, caches, per-user predictions and custom output directories out of commits.

## 3. Evaluate one fold without model training

The [exposure grid](../configs/causal/exposure.yaml) uses two snapshots and reads the full contact cache. Preview it, launch the evaluation and inspect the ranking.

```bash
uv run epidemic-contact --config configs/causal/exposure.yaml --plan
uv run epidemic-contact --config configs/causal/exposure.yaml
uv run python -m epidemic_contact.causal.report --topk P2_exposure_H7_dmin900
```

Each cutoff uses contacts lasting at least 900 seconds in the **preceding 15 days**. The baseline uses April 27 to choose a time-decay parameter. It then scores users who were active and still eligible on May 4. A recorded diagnosis after May 4 at 00:00 UTC and through May 11 at 00:00 UTC counts as a positive outcome for that test.

## 4. Compare models

First preview a small training run. Remove `--plan` when ready. For this comparison the runner prepares just the three snapshots needed by fold 1. Use the full G2 key to select just the seven-day reference model.

```bash
uv run epidemic-contact --groups B0 G2_H7_dmin900 --folds 1 --seeds 0 --plan
uv run epidemic-contact --groups B0 G2_H7_dmin900 --folds 1 --seeds 0
uv run python -m epidemic_contact.causal.report
```

B0 ranks users using seeded random scores to measure chance performance. G2 trains a graph convolutional network on 11 handcrafted features. To evaluate the full comparison, including the TDLG-only model (G3), combined model (G5) and shuffled control (G6), follow the [experiment guide](experiments.md). Preview the cost before starting a full campaign.

## Read the results

The default root for this workflow is `output/runs/causal/`. The top-level directory follows `SAMOVAR_OUTPUT_DIR` if set.

| File relative to the causal root | What to inspect |
|---|---|
| `manifests/<timestamp>-<id>.json` | Requested grid, software versions, Git revision when available and launcher status |
| `summary.json` | Per-fold results and the mean across folds, updated by `report.py` |
| `experiments/P2_exposure_H7_dmin900/fold1/metrics.json` | Validation choice in `tau_selection.selected_tau` and held-out metrics in `best.metrics_test` |
| `experiments/G2_H7_dmin900/fold1/seed0/metrics.json` | Model parameters, test metrics, timing and alignment details |
| `experiments/<spec>/fold<N>/seed<S>/checks.json` | Which timing and evaluation checks passed |
| `experiments/<spec>/fold<N>/seed<S>/preds.npz` | Validation and test labels and scores for later comparisons |

Read **average precision (AP)** alongside the positive fraction in the same test cohort. The positive fraction is the reference level for AP. B0 varies with the random seed. `lift_ap` divides AP by prevalence. JSON stores these rates as fractions, while terminal tables display percentages. With few positives, look at results by fold, uncertainty and the shuffled control before interpreting a difference.

Compare models using the same cutoff dates and feature windows. The earlier single-graph analysis included contacts after some prediction cutoffs, so its scores cannot serve as a direct benchmark for this evaluation.

## Troubleshooting

| Symptom | Next check |
|---|---|
| Missing contact archives | Verify `SAMOVAR_DATA_DIR` points to the directory containing the ZIP files directly. Check that all parts are present. |
| Missing contact cache | Run `uv run python -m epidemic_contact.causal.prepare_data` with the same output directory as the snapshot command. |
| No positives in a fold | Check ID consistency, the diagnosis date range and coverage beyond the cutoff. The pipeline stops when it cannot evaluate a fold. |
| Missing or incompatible PyG wheel | Check the operating system, CPU architecture and Python version against `pyproject.toml`. Use the synthetic test for a CPU-only introduction. |
| A run seems to finish immediately | Check `--plan` and the selected output directory. Completed training runs are skipped unless you request `--force`. |
| An experiment name is ambiguous | Use a full key such as `G5_H7_dmin900_sig7200_k16_full_deg500`. |
