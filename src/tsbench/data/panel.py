"""Selection and organization for split-local panel data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tsbench.config import ExperimentConfig
from tsbench.registry import DATA_BUILDERS

from .loaders import DatasetLoadError, load_dataset_root

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class PreparedPanelSplit:
    name: str
    values: FloatArray
    targets: FloatArray
    observed_target_mask: BoolArray
    panel_ids: list[str]
    target_panel_ids: list[str]
    input_feature_names: list[str]
    target_feature_names: list[str]
    time_index: IntArray
    metadata: dict[str, Any]


@dataclass(frozen=True)
class PreparedPanelData:
    source: str
    train: PreparedPanelSplit
    val: PreparedPanelSplit
    test: PreparedPanelSplit


def _resolve_indices(
    all_names: list[str],
    selected_names: list[str],
    label: str,
) -> list[int]:
    indices: list[int] = []
    missing: list[str] = []
    for name in selected_names:
        try:
            indices.append(all_names.index(name))
        except ValueError:
            missing.append(name)
    if missing:
        raise DatasetLoadError(f"Unknown {label}: {', '.join(missing)}")
    return indices


def _build_split(
    *,
    split_name: str,
    array: FloatArray,
    input_panel_ids: list[str],
    input_panel_indices: list[int],
    target_panel_ids: list[str],
    target_panel_indices: list[int],
    input_feature_names: list[str],
    input_indices: list[int],
    target_feature_names: list[str],
    target_indices: list[int],
    original_mask: BoolArray | None,
    time_resolution: str,
) -> PreparedPanelSplit:
    selected_values = array[:, input_panel_indices, :][:, :, input_indices]
    targets = array[:, target_panel_indices, :][:, :, target_indices]
    if original_mask is None:
        observed_mask = np.ones(targets.shape, dtype=bool)
    else:
        observed_mask = np.broadcast_to(
            original_mask[:, None, None],
            targets.shape,
        ).copy()
    time_index = np.arange(array.shape[0], dtype=np.int64)
    metadata: dict[str, Any] = {
        "time_resolution": time_resolution,
        "time_length": int(array.shape[0]),
    }
    return PreparedPanelSplit(
        name=split_name,
        values=selected_values.astype(np.float64, copy=False),
        targets=targets.astype(np.float64, copy=False),
        observed_target_mask=observed_mask,
        panel_ids=input_panel_ids,
        target_panel_ids=target_panel_ids,
        input_feature_names=input_feature_names,
        target_feature_names=target_feature_names,
        time_index=time_index,
        metadata=metadata,
    )


def build_panel_data(config: ExperimentConfig) -> PreparedPanelData:
    """Build selected panel splits from a preprocessed dataset root."""

    source_root = Path(config.data.root) / config.data.source
    loaded = load_dataset_root(source_root, config.data.source)
    if config.data.source not in {"panel", "panel_15min", "panel_15min_cubic"}:
        raise DatasetLoadError("build_panel_data only supports panel-like sources.")

    panels = loaded.metadata["panels"]
    variables = loaded.metadata["variables"]
    if not isinstance(panels, list) or not isinstance(variables, list):
        raise DatasetLoadError("Panel metadata is missing panels or variables.")

    input_panel_indices = _resolve_indices(panels, config.data.panels, "panels")
    target_panel_indices = _resolve_indices(
        panels,
        config.data.target_panels,
        "target panels",
    )
    input_indices = _resolve_indices(
        variables,
        config.data.input_variables,
        "variables",
    )
    target_indices = _resolve_indices(
        variables, config.data.target_variables, "target variables"
    )

    train_mask = (
        None if loaded.original_masks is None else loaded.original_masks["train"]
    )
    val_mask = None if loaded.original_masks is None else loaded.original_masks["val"]
    test_mask = None if loaded.original_masks is None else loaded.original_masks["test"]

    time_resolution = loaded.metadata["time_resolution"]
    if time_resolution != config.data.time_resolution:
        raise DatasetLoadError(
            "Configured time resolution "
            f"{config.data.time_resolution!r} does not match dataset metadata "
            f"{time_resolution!r}."
        )

    return PreparedPanelData(
        source=config.data.source,
        train=_build_split(
            split_name="train",
            array=loaded.splits["train"],
            input_panel_ids=config.data.panels,
            input_panel_indices=input_panel_indices,
            target_panel_ids=config.data.target_panels,
            target_panel_indices=target_panel_indices,
            input_feature_names=config.data.input_variables,
            input_indices=input_indices,
            target_feature_names=config.data.target_variables,
            target_indices=target_indices,
            original_mask=train_mask,
            time_resolution=time_resolution,
        ),
        val=_build_split(
            split_name="val",
            array=loaded.splits["val"],
            input_panel_ids=config.data.panels,
            input_panel_indices=input_panel_indices,
            target_panel_ids=config.data.target_panels,
            target_panel_indices=target_panel_indices,
            input_feature_names=config.data.input_variables,
            input_indices=input_indices,
            target_feature_names=config.data.target_variables,
            target_indices=target_indices,
            original_mask=val_mask,
            time_resolution=time_resolution,
        ),
        test=_build_split(
            split_name="test",
            array=loaded.splits["test"],
            input_panel_ids=config.data.panels,
            input_panel_indices=input_panel_indices,
            target_panel_ids=config.data.target_panels,
            target_panel_indices=target_panel_indices,
            input_feature_names=config.data.input_variables,
            input_indices=input_indices,
            target_feature_names=config.data.target_variables,
            target_indices=target_indices,
            original_mask=test_mask,
            time_resolution=time_resolution,
        ),
    )


if "panel" not in DATA_BUILDERS.keys():
    DATA_BUILDERS.register("panel", build_panel_data)
if "panel_15min" not in DATA_BUILDERS.keys():
    DATA_BUILDERS.register("panel_15min", build_panel_data)
if "panel_15min_cubic" not in DATA_BUILDERS.keys():
    DATA_BUILDERS.register("panel_15min_cubic", build_panel_data)
