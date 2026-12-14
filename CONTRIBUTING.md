# Contributing to the temporal study

Write code, documentation and terminal messages in English. Work on a branch and keep changes to the protocol separate from file moves or presentation changes.

## Add a comparison

1. State the question and the reference model. For a feature, describe which observations are available at prediction time. Use the [fold definitions](docs/experiments.md#what-one-fold-measures) to check time boundaries.
2. To select existing models, add a small [experiment grid](configs/README.md). For a new variant, add a `Spec` to the [registry](src/epidemic_contact/causal/registry.py) and check that its key is unique. If settings change the meaning of cached inputs or outputs, give them a distinct key or use a fresh output directory.
3. Put shared architectures in [models/](src/epidemic_contact/models/), data readers in [data/](src/epidemic_contact/data/) and temporal logic in [causal/](src/epidemic_contact/causal/). Keep file reads, model runs and plotting out of module imports.
4. Add a synthetic test that would fail if the change broke the protocol. For example, check a contact at the exact cutoff or a diagnosis at the end of the label window.

## Before review

Run these commands from the repository root with Python 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
python src/causal/run_all.py --groups P1 --plan
uv run --isolated --locked --only-group test --python 3.10 python -m unittest discover -s tests -v
git diff --check
```

Describe any training or study-data checks separately. The CPU suite uses synthetic data. If dependencies changed, include the updated `uv.lock` and review the resolved package changes.

## Report a result

Include the commit, dataset version, experiment keys, folds, seeds and command. Keep the [run manifest](docs/experiments.md#recording-an-experiment) with your local results. Identify cached artifacts reused from other runs. Report cohort sizes and prevalence alongside average precision, and compare the same folds and users.

Share only authorized aggregates. Keep study archives, user-level predictions, credentials and generated files out of Git. Check `git status --short` before committing, especially when using custom data and output directories.
