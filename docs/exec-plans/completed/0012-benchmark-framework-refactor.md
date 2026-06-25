# 0012 Benchmark Framework Refactor

> Status: Active. Move to `docs/exec-plans/completed/` after implementation and
> validation.

## Goal

Refactor the repository from a legacy domain-specific project into a generic
multivariate time-series forecasting framework while preserving the existing
single `train.py` / `evaluate.py` entry points and the current registry,
config, model, loss, metric, trainer, and evaluator architecture.

## Scope

- preserve exactly one Python training entry point and one Python evaluation
  entry point;
- rename package, config, docs, tests, and runtime terminology from
  domain-specific semantics to generic panel-style forecasting semantics;
- update the internal supervised data contract to:
  `[batch, input_steps, panel, feature] -> [batch, forecast_steps, target_panel, target_feature]`;
- keep the existing model set, loss set, and training flow unchanged in
  structure;
- rewrite synthetic fixtures and tests so they use generic panel/feature names
  instead of legacy domain names;
- run only the smallest relevant validation scope for this semantic refactor.

## Non-goals

- no new dataset integration;
- no new model integration;
- no duplicate Trainer, Evaluator, Dataset, train entry point, or evaluate
  entry point;
- no full training runs or benchmark reproduction.

## Steps

1. Rename package/docs/config semantics to a generic benchmark vocabulary and
   update package metadata plus architecture checks.
2. Generalize dataset metadata keys, panel-selection logic, reporting labels,
   and config schema without changing the unified training/evaluation design.
3. Rewrite configs and synthetic fixtures around generic `panel_*` and
   `feature_*` naming.
4. Update focused tests and smoke coverage to the new generic semantics.
5. Run the smallest relevant validation scope, then move this plan to
   `completed/`.
