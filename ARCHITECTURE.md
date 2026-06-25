# Architecture

## Scope

This repository provides a single training path and a single evaluation path
for generic multivariate time-series forecasting experiments.

Stage 0 implements CPU-friendly baselines over a panel-style data contract.

Current supported source identifiers:

- `panel`
- `panel_15min`
- `panel_15min_cubic`
- `grid`

Future support for additional datasets, models, and metrics must extend the
existing interfaces instead of adding copied entry points or
experiment-specific trainers.

Current default experiment preference for new benchmark runs:

- data source: `panel_15min`;
- task: past 24 hours to next 24 hours;
- operational config shape: `input_steps=96`, `forecast_steps=96`;
- target panel: `panel_0`.

Implemented model backbones and their framework adaptations are documented in
`docs/models.md`.
Implemented reusable training losses and their framework adaptations are
documented in `docs/losses.md`.

## Repository Structure

```text
config/
scripts/
  train.py
  evaluate.py
  build_benchmark_dataset.py
src/tsbench/
  config.py
  registry.py
  trainer.py
  evaluator.py
  losses.py
  metrics.py
  utils.py
  data/
  models/
tests/
```

## Entry Points

- Training entry point: `scripts/train.py`
- Evaluation entry point: `scripts/evaluate.py`

These scripts only parse arguments, load configuration, and delegate to
reusable `tsbench` functions.

No model-specific or experiment-specific `train_*.py` or `evaluate_*.py`
scripts are allowed.

## Data Flow

```text
raw public benchmark CSV (optional)
    -> benchmark builder
    -> preprocessed split files
    -> loader validation
    -> panel/feature selection
    -> train-only normalization
    -> split-local window construction
    -> model-ready batch arrays
    -> train/evaluate pipeline
```

`docs/data.md` is the human-readable source of truth for supported data shapes,
ordering, units, and mask semantics.

## Data Contract

The generic supervised forecasting contract is:

```text
inputs:  [batch, input_steps, panel, feature]
targets: [batch, forecast_steps, target_panel, target_feature]
```

The model output contract is:

```text
prediction: [batch, forecast_steps, target_panel, target_feature]
```

The framework keeps `input_steps` / `forecast_steps` in configuration and uses
`panel` to denote the entity axis for panel-style multivariate sequences.

## Configuration

Experiments are declared in YAML under `config/<model>/<experiment>.yaml`.

Each experiment is self-contained and must define:

- data source and data root;
- selected panels, variables, and targets;
- input and forecast lengths;
- normalization behavior;
- loss settings;
- model settings;
- evaluation metrics and mask behavior;
- runtime output settings.

Deep inheritance is intentionally avoided. Shell wrappers may select a config
file and override operational settings such as output location, but not define a
second configuration system.

Unless a task explicitly requests otherwise, prefer `panel_15min` baselines
over hourly `panel` baselines when adding new experiment configs or launch
scripts.

## Dependency Boundaries

Allowed high-level dependency direction:

```text
scripts -> tsbench.config
scripts -> tsbench.trainer / tsbench.evaluator

trainer / evaluator -> config, registry, data, metrics, losses, utils, models
models -> utils
data -> utils
config -> utils
registry -> no runtime business dependencies
metrics / losses -> utils
```

Forbidden patterns:

- `data` importing `trainer` or `evaluator`;
- `config` importing `trainer`, `evaluator`, or model implementations;
- duplicated Trainer classes;
- experiment-name branches inside generic modules;
- additional Python train/evaluate entry points.

The repository includes automated architecture checks for these constraints.

## Baseline Training Design

The baseline path uses PyTorch and remains CPU-friendly for local smoke tests:

- input data comes from a panel-style source;
- the baseline output follows
  `[batch, forecast_steps, target_panel, target_feature]`;
- recurrent and Transformer-style models consume
  `[batch, input_steps, panel, feature]`;
- flattened baselines encode `panel * feature` variates while keeping the
  unified batch contract intact;
- local tests use synthetic data and a small CPU run only.

This is a real trainable baseline and not a claim of state-of-the-art modeling.

## Required Artifacts

Each successful training run saves:

- `config.yaml`
- `resolved_config.yaml`
- `checkpoint.pt`
- `best_checkpoint.pt`
- `last_checkpoint.pt`
- `training_log.json`
- `metrics.json`
- `normalization.npz`
- `figures/test_predictions_lead_{1,6,12,24}_{full,first_300}.png`

Evaluation reuses the saved configuration, checkpoint, and normalization state
from the run directory.
