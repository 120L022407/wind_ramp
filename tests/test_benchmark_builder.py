from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tsbench.config import load_config
from tsbench.data.loaders import load_dataset_root
from tsbench.data.normalization import apply_normalization, fit_normalization
from tsbench.data.panel import build_panel_data
from tsbench.data.windows import build_windowed_data

from .helpers import (
    ETT_TRAIN_LENGTH,
    ETT_VAL_LENGTH,
    ETT_VARIABLES,
    create_benchmark_dataset_root,
)


@pytest.mark.parametrize("dataset_name", ["etth1", "etth2", "traffic"])
def test_build_public_benchmark_hourly_roots_from_synthetic_csv(
    tmp_path: Path,
    dataset_name: str,
) -> None:
    dataset_root = create_benchmark_dataset_root(tmp_path, dataset_name)
    loaded = load_dataset_root(dataset_root / "panel", "panel")

    assert loaded.metadata["dataset_name"] == dataset_name
    assert loaded.metadata["source"] == "panel"
    assert loaded.original_masks is None

    if dataset_name in {"etth1", "etth2"}:
        assert loaded.splits["train"].shape == (ETT_TRAIN_LENGTH, 1, len(ETT_VARIABLES))
        assert loaded.splits["val"].shape == (ETT_VAL_LENGTH, 1, len(ETT_VARIABLES))
        assert loaded.metadata["panels"] == ["panel_0"]
        assert loaded.metadata["variables"] == ETT_VARIABLES
        assert loaded.metadata["target_variables"] == ["OT"]
    else:
        assert loaded.splits["train"].shape == (84, 6, 1)
        assert loaded.splits["val"].shape == (12, 6, 1)
        assert loaded.splits["test"].shape == (24, 6, 1)
        assert loaded.metadata["variables"] == ["occupancy"]
        assert loaded.metadata["target_panels"] == loaded.metadata["panels"]


@pytest.mark.parametrize("dataset_name", ["etth1", "etth2", "traffic"])
def test_build_public_benchmark_15min_roots_store_original_mask(
    tmp_path: Path,
    dataset_name: str,
) -> None:
    dataset_root = create_benchmark_dataset_root(tmp_path, dataset_name)
    hourly = load_dataset_root(dataset_root / "panel", "panel")
    dense = load_dataset_root(dataset_root / "panel_15min", "panel_15min")

    assert dense.original_masks is not None
    assert dense.metadata["interpolation"]["applied_within_split"] is True
    assert dense.metadata["derived_from"] == "panel"

    for split_name in ("train", "val", "test"):
        hourly_split = hourly.splits[split_name]
        dense_split = dense.splits[split_name]
        original_mask = dense.original_masks[split_name]
        assert dense_split.shape[0] == ((hourly_split.shape[0] - 1) * 4) + 1
        assert original_mask.shape == (dense_split.shape[0],)
        assert original_mask.dtype == bool
        assert np.all(original_mask[::4])
        assert int(original_mask.sum()) == hourly_split.shape[0]
        assert np.allclose(dense_split[original_mask], hourly_split)


@pytest.mark.parametrize(
    ("config_path", "source", "time_resolution"),
    [
        ("config/gru/etth1_hourly_96_192.yaml", "panel", "1h"),
        ("config/gru/etth1_15min_384_768.yaml", "panel_15min", "15min"),
    ],
)
def test_etth1_example_configs_build_prepared_panel_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_path: str,
    source: str,
    time_resolution: str,
) -> None:
    benchmark_parent = tmp_path / "benchmarks"
    create_benchmark_dataset_root(tmp_path, "etth1")
    monkeypatch.setenv("TS_BENCHMARK_DATA_ROOT", str(benchmark_parent))

    config = load_config(config_path)
    prepared = build_panel_data(config)

    assert prepared.source == source
    assert prepared.train.values.shape[1:] == (1, len(ETT_VARIABLES))
    assert prepared.train.targets.shape[1:] == (1, 1)
    assert prepared.train.panel_ids == ["panel_0"]
    assert prepared.train.target_panel_ids == ["panel_0"]
    assert prepared.train.target_feature_names == ["OT"]
    assert prepared.train.metadata["time_resolution"] == time_resolution


@pytest.mark.parametrize("dataset_name", ["etth1", "etth2", "traffic"])
@pytest.mark.parametrize(
    ("source", "time_resolution", "input_steps", "forecast_steps"),
    [
        ("panel", "1h", 8, 4),
        ("panel_15min", "15min", 8, 4),
    ],
)
def test_benchmark_window_shapes_follow_panel_contract(
    tmp_path: Path,
    dataset_name: str,
    source: str,
    time_resolution: str,
    input_steps: int,
    forecast_steps: int,
) -> None:
    dataset_root = create_benchmark_dataset_root(tmp_path, dataset_name)
    loaded = load_dataset_root(dataset_root / source, source)

    panels = loaded.metadata["panels"]
    variables = loaded.metadata["variables"]
    target_panels = loaded.metadata["target_panels"]
    target_variables = loaded.metadata["target_variables"]
    config_path = tmp_path / f"{dataset_name}_{source}.yaml"
    config_path.write_text(
        f"""
experiment:
  name: {dataset_name}_{source}_window_test
  seed: 7
runtime:
  output_root: outputs
data:
  root: {dataset_root}
  source: {source}
  panels: [{", ".join(panels)}]
  target_panels: [{", ".join(target_panels)}]
  input_variables: [{", ".join(variables)}]
  target_variables: [{", ".join(target_variables)}]
  time_resolution: {time_resolution}
  input_steps: {input_steps}
  forecast_steps: {forecast_steps}
normalization:
  enabled: true
  method: zscore
  fit_split: train
  apply_to_inputs: true
model:
  name: gru
  hidden_size: 8
  num_layers: 1
  dropout: 0.0
trainer:
  device: cpu
  batch_size: 4
  epochs: 1
  patience: 1
  learning_rate: 0.001
  weight_decay: 0.0
  min_delta: 0.0
evaluation:
  metrics: [mae]
  real_observation_only: true
""",
        encoding="utf-8",
    )

    config = load_config(config_path)
    prepared = build_panel_data(config)
    windowed = build_windowed_data(prepared, config)

    assert windowed.train.inputs.shape[1:] == (
        input_steps,
        len(panels),
        len(variables),
    )
    assert windowed.train.targets.shape[1:] == (
        forecast_steps,
        len(target_panels),
        len(target_variables),
    )
    assert windowed.train.observed_target_mask.shape == windowed.train.targets.shape

    if source == "panel":
        assert np.all(windowed.train.observed_target_mask)
    else:
        expected_mask = np.array([True, False, False, False], dtype=bool)
        assert np.array_equal(
            windowed.train.observed_target_mask[0, :, 0, 0],
            expected_mask,
        )


def test_etth1_normalization_still_fits_train_only(tmp_path: Path) -> None:
    dataset_root = create_benchmark_dataset_root(tmp_path, "etth1", include_15min=False)
    loaded = load_dataset_root(dataset_root / "panel", "panel")

    train = loaded.splits["train"]
    val = loaded.splits["val"]
    state = fit_normalization(train, ETT_VARIABLES)
    normalized_train = apply_normalization(train, state)
    normalized_val = apply_normalization(val, state)

    assert np.allclose(normalized_train.mean(axis=(0, 1)), np.zeros(len(ETT_VARIABLES)))
    assert not np.allclose(
        normalized_val.mean(axis=(0, 1)),
        np.zeros(len(ETT_VARIABLES)),
    )
