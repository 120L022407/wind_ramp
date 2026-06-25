# 0007 Single Target Panel

## Goal

Change the forecasting target from all input panels to a configurable
single-panel target (`panel_0`) while keeping the existing unified training and
evaluation framework.

## Non-goals

- No new train/evaluate entry points.
- No new Trainer, Evaluator, Dataset, or second config system.
- No input-side panel reduction unless required by the documented data
  contract.
- No real-data training or full benchmark runs.

## Scope

- Add explicit `data.target_panels` support to the config schema.
- Keep `data.panels` as the input panel selection.
- Slice targets, masks, and target panel metadata independently from input
  panels.
- Build model output panel count from the target panel axis.
- Update evaluator reporting to label target-panel figures correctly.
- Update current experiment YAMLs, docs, and focused synthetic tests.

## Acceptance Commands

```bash
python3 -m pytest tests/test_config.py tests/test_windows.py tests/test_model_shapes.py
python3 -m pytest tests/test_smoke.py
python3 -m ruff check .
python3 -m ruff format --check .
PYTHONPATH=src python3 -m mypy src tests scripts
PYTHONPATH=src python3 scripts/check_architecture.py
```

## Risks

- Existing code assumed one panel list for both inputs and targets. This
  change introduces separate target-panel metadata and must preserve figure
  labeling and checkpoint rebuild behavior.

## Done Definition

- Input remains four-panel by default.
- Target/prediction shape becomes `[batch, 24, 1, 1]` for current configs.
- Unified training/evaluation still works without model branches.
