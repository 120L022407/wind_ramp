# 0013 Public Benchmark Dataset Integration

> Status: Active. Move to `docs/exec-plans/completed/` after implementation and
> validation.

## Goal

Integrate ETTh1, ETTh2, and Traffic into the existing generic multivariate
time-series forecasting framework by adding dataset build/read support,
documenting their panel contracts, and covering the data flow with focused
tests.

## Scope

- keep exactly one Python training entry point and one Python evaluation entry
  point;
- reuse the current `panel` / `panel_15min` runtime contract and existing
  loader / window / trainer / evaluator design;
- add benchmark dataset builders for ETTh1, ETTh2, and Traffic hourly data;
- add split-local 15-minute derivation with `original_mask` for real-point-only
  evaluation;
- document variable ordering, target selection, split strategy, and
  normalization expectations for the new datasets;
- add focused synthetic tests plus config smoke coverage.

## Non-goals

- no new model integration;
- no duplicate Trainer, Evaluator, Dataset, training entry point, or evaluation
  entry point;
- no full training runs;
- no benchmark result reproduction.

## Steps

1. Add benchmark dataset specs plus a builder that converts public raw files
   into the existing preprocessed `panel` / `panel_15min` layout.
2. Record the ETTh1, ETTh2, and Traffic contracts in `docs/data.md`, including
   panel/variable interpretation and split-local 15-minute mask semantics.
3. Add example configs for ETTh1 hourly and 15-minute experiments using the
   existing config schema.
4. Add synthetic ETTh1/ETTh2/Traffic-like tests for loading, split-local
   interpolation, mask alignment, config loading, and train-only normalization
   checks.
5. Run the smallest relevant dataset/config validation scope, then move this
   plan to `completed/`.
