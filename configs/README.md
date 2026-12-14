# Experiment configurations

For the [temporal evaluation](../docs/experiments.md), choose a **grid** from [causal/](causal/). The grid selects existing models and splits. The [registry](../src/epidemic_contact/causal/registry.py) defines the variants and [spec.py](../src/epidemic_contact/causal/spec.py) defines defaults and cutoff dates.

| Grid | Purpose | Work on a fresh output directory |
|---|---|---|
| [exposure.yaml](causal/exposure.yaml) | Score exposure on fold 1 (P2) | Two snapshots, no model fitting |
| [reference.yaml](causal/reference.yaml) | Compare all 11 reference specifications (P1) | Seven snapshots, one TDLG configuration and 275 model runs |

From the repository root in the [training environment](../docs/data.md), preview a smaller version of the reference comparison.

```bash
uv run epidemic-contact --config configs/causal/reference.yaml --folds 1 --seeds 0 --plan
```

Remove `--plan` to run. The same preview also works with only the CPU test dependencies.

```bash
uv run --isolated --locked --only-group test --python 3.10 python src/causal/run_all.py --config configs/causal/reference.yaml --folds 1 --seeds 0 --plan
```

## Defining a grid

- `groups` is a required list of group names, model names or full keys. A short name such as `G5` selects all its variants. Use a full key to isolate a comparison.
- `folds` is an optional list of distinct numbers from 1 through 5. The default uses all five folds.
- `seeds` is an optional list of distinct nonnegative integers. The default uses 0 through 4. P2 ignores training seeds.
- A command-line list replaces its whole YAML field. Use the other launcher flags to control runtime options such as `--cpu`.

For example, to compare G2 and G5 on a single split with the same seed, save this grid under `configs/causal/`.

```yaml
groups: [G2_H7_dmin900, G5_H7_dmin900_sig7200_k16_full_deg500]
folds: [1]
seeds: [0]
```

## Other configuration families

[explore/](explore/) configures descriptive plots. The [historical pipelines](../docs/legacy.md) use [gnn/](gnn/), [tdlg_embed/](tdlg_embed/), [baseline/](baseline/), [anomaly/](anomaly/), [svd/](svd/), [tgnn/](tgnn/) and [optuna/](optuna/). Pass these files to their matching modules. They have their own schemas.
