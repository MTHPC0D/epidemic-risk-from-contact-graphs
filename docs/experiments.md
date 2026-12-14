# Temporal evaluation of future diagnosis predictions

[Project setup and data preparation](data.md) · [Experiment registry](../src/epidemic_contact/causal/registry.py)

Use this pipeline to evaluate a **future recorded diagnosis**. Here, a diagnosis is the dated self-report used as a label in the [source dataset](data.md). Each cutoff gets its own graph, features and eligible population. The original single-graph experiments remain available in [gnn](../src/epidemic_contact/legacy/gnn/) and [tdlg](../src/epidemic_contact/legacy/tdlg/). Their outputs use separate directories.

## What one fold measures

All cutoffs are at midnight UTC in 2020. A snapshot is the graph computed for one cutoff `T`. The primary protocol (P0) applies four rules.

1. Keep contact events that start in `[T − 15 days, T)` and last at least 900 seconds.
2. Build the graph from everyone active in that window. Restrict prediction to users without a recorded diagnosis at or before `T`. A previously diagnosed user can still contribute context to the graph.
3. Label an eligible user positive when `T < diagnosis <= T + H`. The main horizon `H` is seven days. A missing diagnosis contributes no positive label. Infection times are unavailable.
4. Fit the feature scaler on eligible training users. Use training labels to calculate class weights, validation AP for GNN early stopping and validation F1 for the decision threshold. Score the test set once after selection.

| Fold | Train | Validate | Test | Seven-day test outcome window |
|---:|---|---|---|---|
| 1 | Apr 20 | Apr 27 | May 4 | (May 4, May 11] |
| 2 | Apr 27 | May 4 | May 11 | (May 11, May 18] |
| 3 | May 4 | May 11 | May 18 | (May 18, May 25] |
| 4 | May 11 | May 18 | May 25 | (May 25, Jun 1] |
| 5 | May 18 | May 25 | Jun 1 | (Jun 1, Jun 8] |

Consecutive observation windows overlap by eight days. Users can return in multiple snapshots. The cutoffs enforce chronological ordering, and the folds share observations. The 14-day sensitivity analysis also has overlapping label windows. Interpret uncertainty with these dependencies in mind.

## Running experiments

Run everything from the **repository root**. Use [the preparation guide](data.md) once per dataset version. For a first look at cohort sizes, run the diagnostic before computing any embeddings.

```bash
uv run python -m epidemic_contact.causal.prepare_data
uv run python -m epidemic_contact.causal.diagnose --d-min 900 300 --caps 250 500 1000
```

### Plan a comparison

```bash
python src/causal/run_all.py --groups P1 P2 --seeds 0 1 2 --plan
```

P1 contains 11 specifications. Three seeds and five folds produce 165 model runs. P2 is a separate deterministic baseline. For the full comparison with those settings, run the following command after checking resources.

```bash
uv run epidemic-contact --groups P1 P2 --seeds 0 1 2
```

To track a shared selection in Git, use a [YAML grid](../configs/README.md). Preview the reference grid with a single fold and seed.

```bash
uv run epidemic-contact --config configs/causal/reference.yaml --folds 1 --seeds 0 --plan
```

Use `--folds 1` to limit preprocessing and evaluation to the first fold. Training requires three snapshots. P2 alone needs only the validation and test snapshots. The default training seeds are 0–4. The CPU handles spectral decomposition even when training uses a GPU.

### Run only the first TDLG comparison

This explicit sequence limits graph construction to the three required cutoffs. It builds 16 spectral coordinates, then compares a handcrafted GCN against the same GCN with TDLG features.

```bash
uv run python -m epidemic_contact.causal.snapshot --cutoffs 2020-04-20 2020-04-27 2020-05-04
uv run python -m epidemic_contact.causal.tdlg --cutoffs 2020-04-20 2020-04-27 2020-05-04 --k-max 16
uv run python -m epidemic_contact.causal.train --experiments G2_H7_dmin900 G5_H7_dmin900_sig7200_k16_full_deg500 --folds 1 --seeds 0
uv run python -m epidemic_contact.causal.report --delta G5_H7_dmin900_sig7200_k16_full_deg500 G2_H7_dmin900
```

The runner and trainer accept groups, short names and full keys. **A short name selects every matching registered variant.** For example, `--groups G5` includes different horizons, filters and normalization choices. Use the complete key for a single specification. The reporting script accepts a short name only if it resolves to one saved experiment.

## Experiment catalogue

### Main comparison (P1)

| ID | Model | User inputs |
|---|---|---|
| B0 | Seeded random ranking (registry name `prevalence`) | No predictive features |
| B1 | Logistic regression | 11 handcrafted features |
| B2 | LightGBM | 11 handcrafted features |
| G1 | GCN | Six handcrafted features |
| G2 | GCN | All 11 handcrafted features |
| G3 | GCN | TDLG only |
| G4 | GCN | TDLG and six handcrafted features |
| G5 | GCN | TDLG and all 11 handcrafted features |
| G6 | GCN | TDLG rows shuffled across users and all 11 handcrafted features |
| G7 | GraphSAGE | Same inputs as G5 |
| G8 | GATv2 | Same inputs as G5 |

Compare **G5 with G2** for the incremental value of the embedding, **G5 with G3** for the contribution of the handcrafted features, and **G5 with G6** for the importance of assigning the correct vector to each user.

### Exposure score (P2)

[baselines.py](../src/epidemic_contact/causal/baselines.py) sums sigmoid duration weights multiplied by `exp(−(T − contact_time) / τ)` for contacts with neighbors diagnosed by `T`. It selects τ from 2, 12, 24 and 72 hours using validation AP and also reports distinct diagnosed neighbors and contact duration with those neighbors.

The handcrafted `causal_exposure` feature uses a stricter event rule. The neighbor must already have been diagnosed **at contact time**. P2 can also use a diagnosis recorded between that contact and the cutoff.

### Sensitivity analyses and controls

| Group | Change from P1 |
|---|---|
| P3 | G2, G3 and G5 with a 14-day target horizon |
| P4 | G5 with σ = 1 or 4 hours. The corresponding 3σ support becomes 3 or 12 hours. |
| P5 | G2, G3 and G5 with a five-minute minimum duration |
| P6 | G5 without Gaussian decay or without duration factors in the adjacency, retaining the time support |
| P7 | G5 with 8 or 32 coordinates. P1 supplies the 16-dimensional reference. |
| P8 | G5 with 250 or 1,000 contacts per user in the line graph |
| NORM | G3 and G5 with symmetric normalization before eigendecomposition |
| DIAG | Unaligned G5 for internal diagnostics only |

`ALL` requests P1–P8 and NORM. DIAG is separate. **NORM is experimental.** The original normalized eigensolver run did not converge within its time budget. The runner passes `--normalize sym` to the builder and keeps the normalized artifacts under a separate key.

## From contacts to predictions

| Stage | Implementation | What happens |
|---|---|---|
| Protocol | [spec.py](../src/epidemic_contact/causal/spec.py), [protocol.py](../src/epidemic_contact/causal/protocol.py) | Define cutoffs, horizons, model settings and artifact names. Read contact timestamps and diagnosis dates. |
| Snapshot | [snapshot.py](../src/epidemic_contact/causal/snapshot.py) | Aggregate user pairs, compute features and eligibility, and retain the event arrays for the TDLG. Derive labels when applying the horizon. |
| Embedding | [tdlg.py](../src/epidemic_contact/causal/tdlg.py) | Build a sparse event adjacency, estimate the leading eigenvectors and pool the vectors into user features. |
| Alignment | [align.py](../src/epidemic_contact/causal/align.py) | Use people shared with the training graph to fit an orthogonal Procrustes rotation for each later snapshot. Alignment uses embeddings without labels and is skipped when fewer than 10 × k users overlap. |
| Training | [train.py](../src/epidemic_contact/causal/train.py), [GNN architecture](../src/epidemic_contact/models/gnn.py) | Assemble inputs, scale features, train and evaluate. The default GNN has two layers of width 64. Use `--minibatch` with the trainer to sample neighbors. |
| Evaluation | [checks.py](../src/epidemic_contact/causal/checks.py), [metrics.py](../src/epidemic_contact/causal/metrics.py) | Check time boundaries and cohort eligibility, record evaluation settings, then calculate classification and ranking metrics. |

The six-feature subset comprises degree, contact count, total duration, days since first observed contact, betweenness and causal exposure. The full set adds maximum duration, distinct active days, the standard deviation of contact timestamps, the coefficient of variation of duration and the diagnosed-neighbor rate. That last value divides exposure **events** by degree, so repeated contacts can push it above one. The default betweenness estimate uses up to 500 samples. `--bc-samples 0` sets the feature to zero and is intended for small checks.

For contact `i` with duration `d_i` in seconds, `w_i = sigmoid((d_i − 900) / 300)`. The reference adjacency connects events that share an endpoint with `0 < Δt < 3σ`. For σ = 7,200 seconds, the maximum time gap is six hours.

```text
A[i,j] = w_i × w_j × exp(−Δt² / (2σ²))
```

Seeded sampling caps each user's event list at 500 before pairing. `--cap-mode first` reproduces the older chronological cap. `eigsh` uses a fixed starting vector and default tolerance 1e-6. Coordinates are sorted by descending absolute eigenvalue and scaled by the square root of that magnitude. The pooled user vector is the duration-weighted mean over incident events.

## Reports and artifacts

After P1, the following commands summarize saved runs, compare matched predictions and inspect resource usage.

```bash
uv run python -m epidemic_contact.causal.report --delta G5 G2 --delta G5 G3 --delta G5 G6 --topk G5
uv run python -m epidemic_contact.causal.runtime
uv run python -m epidemic_contact.causal.embed_quality --normalize none --k 16
```

[report.py](../src/epidemic_contact/causal/report.py) averages metrics across seeds within each fold and then gives each available fold equal weight. For paired ΔAP it averages **scores** across seeds first and resamples test users within each shared fold (2,000 draws by default). Those two aggregations can differ. The report checks label array equality. Confirm that cohorts and row order match before comparing different data preparations. Top-k tables use alert budgets of 0.1%, 0.5%, 1% and 2% of eligible users.

```text
output/runs/causal/
├── manifests/<timestamp>-<id>.json
├── diagnostic.json
├── snapshots/dmin900s_obs15d/T2020-04-20/
│   ├── snapshot.npz
│   └── meta.json
├── tdlg/<configuration>/T<date>/
│   ├── emb.npz
│   └── meta.json
├── experiments/
│   ├── <spec>/fold<N>/seed<S>/
│   │   ├── metrics.json
│   │   ├── checks.json
│   │   ├── curve.json
│   │   └── preds.npz
│   └── P2_exposure_H7_dmin900/fold<N>/
│       ├── metrics.json
│       └── preds.npz
├── summary.json
├── runtime.json
└── embed_quality.json
```

`preds.npz` stores `y_true` and `y_score` for testing, plus `y_true_val` and `y_score_val` for validation. P2 includes its checks in `metrics.json` and has no training seed. [results.py](../src/epidemic_contact/causal/results.py) maps archived JSON keys to their English equivalents in memory. New reports use English keys. External consumers of older files can call `epidemic_contact.causal.results.read_result(path)` to normalize them.

### Recording an experiment

Each launch through `epidemic-contact` or `run_all.py` writes a unique JSON file to `manifests/`. The file records the resolved specifications, folds, cutoffs, seeds, planned build and baseline commands, key software versions and UTC times. When running from a Git checkout it also records the commit and whether tracked files had local changes, if available. Set `SAMOVAR_DATA_VERSION` to a non-sensitive dataset label before launching. The label is optional and user-supplied.

The status starts as `running`, changes to `completed` on success or `failed` on a caught error, and may remain `running` if a process is killed. Standalone stages and `--plan` skip this record. The manifest describes the request. A cached result may come from an earlier launch. To reproduce a run from scratch, use the same commit, data and settings with a fresh output directory.

### Reusing work safely

- Rerun the same command after an interruption. The planner checks for `snapshot.npz` and `emb.npz`. Training skips an existing `metrics.json`. `--skip-build` assumes all inputs already exist.
- `run_all.py --force` repeats training. To rebuild snapshots or embeddings, use `--force` on the corresponding builder. Use a separate `SAMOVAR_OUTPUT_DIR` for different data versions or incompatible settings.
- The standalone embedding builder defaults to 32 dimensions. The runner requests the largest dimension needed for each selected configuration. The cache key omits the dimension. If you plan P7 later, use `--k-max-force --k-max 32` on the initial run or rebuild an existing 16-dimensional basis with `tdlg.py --k-max 32 --force`.
- [status.sh](../scripts/status.sh) reads the original three-seed campaign logs produced by an external launcher. The regular runner prints progress to the terminal. Use [runtime.py](../src/epidemic_contact/causal/runtime.py) to aggregate measured timings and [subpop.py](../src/epidemic_contact/causal/subpop.py) for the diagnosed-neighbor subgroup. The subgroup script expects reference G5 predictions for seed 0 in all five folds.

## Interpreting results on the study data

Check the number of positive outcomes and the available follow-up before comparing horizons. Seven-day prevalence ranged from 0.030% to 0.119% (91–357 positives per snapshot). The June 1 cohort had the same positive count at 7, 14 and 30 days. Limited follow-up makes the 14-day results difficult to interpret beyond folds 1–3.

Only 0.5–3.6% of active users had a known diagnosed neighbor. The P2 AUC ranged from 50.0% to 50.4%. In the first raw TDLG snapshot, the top 0.1% of users accounted for 97.8% of embedding mass. Only four of 16 dimensions had absolute correlation above 0.1 after alignment to the next cutoff. These observations motivate checking coverage, localization and the shuffled control whenever the data or graph construction changes.
