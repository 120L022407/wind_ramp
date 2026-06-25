"""Build public benchmark raw files into the existing panel dataset layout."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray

from .loaders import DATASET_SPLITS, LoadedDataset, load_dataset_root

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
SplitMap = dict[str, FloatArray]
MaskMap = dict[str, BoolArray]
SplitFn = Callable[[int], dict[str, slice]]

SUPPORTED_BENCHMARK_DATASETS = frozenset({"etth1", "etth2", "traffic"})
ETT_VARIABLES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
ETT_TARGET_VARIABLES = ["OT"]
TRAFFIC_VARIABLES = ["occupancy"]
TIMESTAMP_COLUMN_NAMES = frozenset({"date", "time", "timestamp", "datetime"})


class BenchmarkBuildError(ValueError):
    """Raised when a raw benchmark file cannot be converted."""


@dataclass(frozen=True)
class ParsedCsvTable:
    column_names: list[str]
    values: FloatArray
    time_labels: list[str]


@dataclass(frozen=True)
class BenchmarkPanelBundle:
    dataset_name: str
    panels: list[str]
    variables: list[str]
    target_panels: list[str]
    target_variables: list[str]
    values: FloatArray
    time_resolution: str
    layout_kind: str
    split_strategy: str
    units: dict[str, str]


@dataclass(frozen=True)
class BuiltBenchmarkSource:
    dataset_name: str
    source: str
    root: Path
    split_shapes: dict[str, tuple[int, ...]]
    original_mask_shapes: dict[str, tuple[int, ...]] | None


@dataclass(frozen=True)
class BenchmarkBuildResult:
    dataset_name: str
    dataset_root: Path
    sources: dict[str, BuiltBenchmarkSource]


def _is_float(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def _read_csv_table(csv_path: Path) -> ParsedCsvTable:
    if not csv_path.is_file():
        raise BenchmarkBuildError(f"Raw benchmark file does not exist: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        rows = [row for row in reader if row]

    if len(rows) < 2:
        raise BenchmarkBuildError("Raw benchmark CSV must contain a header and data.")

    header = [item.strip() for item in rows[0]]
    data_rows = rows[1:]
    expected_width = len(header)
    if expected_width == 0:
        raise BenchmarkBuildError("Raw benchmark CSV header must not be empty.")

    normalized_header = [name.lower() for name in header]
    skip_first_column = normalized_header[0] in TIMESTAMP_COLUMN_NAMES
    if not skip_first_column and not _is_float(data_rows[0][0].strip()):
        skip_first_column = True

    value_columns = header[1:] if skip_first_column else header
    if not value_columns:
        raise BenchmarkBuildError("Raw benchmark CSV must contain numeric columns.")

    time_labels: list[str] = []
    parsed_rows: list[list[float]] = []
    for row_index, row in enumerate(data_rows, start=1):
        if len(row) != expected_width:
            raise BenchmarkBuildError(
                f"CSV row {row_index} has width {len(row)}; expected {expected_width}."
            )
        stripped = [item.strip() for item in row]
        if skip_first_column:
            time_labels.append(stripped[0])
            numeric_cells = stripped[1:]
        else:
            time_labels.append(str(row_index - 1))
            numeric_cells = stripped
        if len(numeric_cells) != len(value_columns):
            raise BenchmarkBuildError("CSV numeric column count changed across rows.")
        try:
            parsed_rows.append([float(cell) for cell in numeric_cells])
        except ValueError as exc:
            raise BenchmarkBuildError(
                f"CSV row {row_index} contains a non-numeric value."
            ) from exc

    values = np.asarray(parsed_rows, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0:
        raise BenchmarkBuildError("Parsed benchmark CSV must produce a 2D array.")
    return ParsedCsvTable(
        column_names=value_columns,
        values=values,
        time_labels=time_labels,
    )


def _split_etth(length: int) -> dict[str, slice]:
    train_end = 12 * 30 * 24
    val_end = train_end + (4 * 30 * 24)
    minimum_length = 20 * 30 * 24
    if length < minimum_length:
        raise BenchmarkBuildError(
            "ETTh benchmark requires at least 20 months of hourly rows "
            f"({minimum_length}), got {length}."
        )
    return {
        "train": slice(0, train_end),
        "val": slice(train_end, val_end),
        "test": slice(val_end, length),
    }


def _split_traffic(length: int) -> dict[str, slice]:
    if length < 10:
        raise BenchmarkBuildError(
            "Traffic benchmark requires at least 10 hourly rows for split creation."
        )
    train_count = int(length * 0.7)
    test_count = int(length * 0.2)
    val_count = length - train_count - test_count
    if train_count <= 0 or val_count <= 0 or test_count <= 0:
        raise BenchmarkBuildError(
            "Traffic benchmark split produced an empty train/val/test section."
        )
    val_end = train_count + val_count
    return {
        "train": slice(0, train_count),
        "val": slice(train_count, val_end),
        "test": slice(val_end, length),
    }


def _validate_unique_names(names: list[str], label: str) -> None:
    if any(not name for name in names):
        raise BenchmarkBuildError(f"{label} names must be non-empty strings.")
    if len(set(names)) != len(names):
        raise BenchmarkBuildError(f"{label} names must be unique.")


def _build_etth_bundle(
    dataset_name: str,
    parsed: ParsedCsvTable,
) -> BenchmarkPanelBundle:
    if parsed.column_names != ETT_VARIABLES:
        raise BenchmarkBuildError(
            f"{dataset_name} columns must be {ETT_VARIABLES}, got "
            f"{parsed.column_names}."
        )

    values = parsed.values[:, None, :]
    return BenchmarkPanelBundle(
        dataset_name=dataset_name,
        panels=["panel_0"],
        variables=list(ETT_VARIABLES),
        target_panels=["panel_0"],
        target_variables=list(ETT_TARGET_VARIABLES),
        values=values.astype(np.float64, copy=False),
        time_resolution="1h",
        layout_kind="single_panel_multivariate",
        split_strategy="train[:12*30*24], val[12*30*24:16*30*24], test[16*30*24:]",
        units={name: "benchmark_native_unit" for name in ETT_VARIABLES},
    )


def _build_traffic_bundle(parsed: ParsedCsvTable) -> BenchmarkPanelBundle:
    panel_names = list(parsed.column_names)
    _validate_unique_names(panel_names, "Traffic panel")
    values = parsed.values[:, :, None]
    return BenchmarkPanelBundle(
        dataset_name="traffic",
        panels=panel_names,
        variables=list(TRAFFIC_VARIABLES),
        target_panels=list(panel_names),
        target_variables=list(TRAFFIC_VARIABLES),
        values=values.astype(np.float64, copy=False),
        time_resolution="1h",
        layout_kind="multi_panel_univariate",
        split_strategy="train:70%, val:10%, test:20% in chronological order",
        units={"occupancy": "fraction"},
    )


def _build_hourly_bundle(
    dataset_name: str,
    parsed: ParsedCsvTable,
) -> tuple[BenchmarkPanelBundle, SplitFn]:
    if dataset_name in {"etth1", "etth2"}:
        return _build_etth_bundle(dataset_name, parsed), _split_etth
    if dataset_name == "traffic":
        return _build_traffic_bundle(parsed), _split_traffic
    raise BenchmarkBuildError(
        f"Unsupported benchmark dataset: {dataset_name}. "
        f"Expected one of {sorted(SUPPORTED_BENCHMARK_DATASETS)}."
    )


def _slice_splits(values: FloatArray, split_fn: SplitFn) -> SplitMap:
    slices = split_fn(values.shape[0])
    split_values: SplitMap = {}
    for split_name in DATASET_SPLITS:
        split_array = values[slices[split_name]]
        if split_array.shape[0] == 0:
            raise BenchmarkBuildError(f"{split_name} split is empty.")
        split_values[split_name] = split_array.astype(np.float64, copy=False)
    return split_values


def _densify_hourly_split(array: FloatArray) -> tuple[FloatArray, BoolArray]:
    time_length, panel_count, variable_count = array.shape
    if time_length == 0:
        raise BenchmarkBuildError("Cannot densify an empty split.")
    if time_length == 1:
        return array.copy(), np.ones((1,), dtype=bool)

    dense_length = (time_length - 1) * 4 + 1
    hourly_positions = np.arange(time_length, dtype=np.float64)
    dense_positions = np.arange(dense_length, dtype=np.float64) / 4.0

    flattened = array.reshape(time_length, panel_count * variable_count)
    dense_flattened = np.zeros((dense_length, flattened.shape[1]), dtype=np.float64)
    for column_index in range(flattened.shape[1]):
        dense_flattened[:, column_index] = np.interp(
            dense_positions,
            hourly_positions,
            flattened[:, column_index],
        )

    original_mask = np.zeros((dense_length,), dtype=bool)
    original_mask[::4] = True
    dense_values = dense_flattened.reshape(dense_length, panel_count, variable_count)
    return dense_values, original_mask


def _build_15min_splits(hourly_splits: SplitMap) -> tuple[SplitMap, MaskMap]:
    dense_splits: SplitMap = {}
    original_masks: MaskMap = {}
    for split_name, split_array in hourly_splits.items():
        dense_values, original_mask = _densify_hourly_split(split_array)
        dense_splits[split_name] = dense_values
        original_masks[split_name] = original_mask
    return dense_splits, original_masks


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_panel_root(
    root: Path,
    *,
    source: str,
    bundle: BenchmarkPanelBundle,
    splits: SplitMap,
    original_masks: MaskMap | None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for split_name, array in splits.items():
        np.save(root / f"{split_name}.npy", array)
        if original_masks is not None:
            np.save(root / f"{split_name}_original_mask.npy", original_masks[split_name])

    metadata: dict[str, Any] = {
        "source": source,
        "dataset_name": bundle.dataset_name,
        "panels": bundle.panels,
        "variables": bundle.variables,
        "target_panels": bundle.target_panels,
        "target_variables": bundle.target_variables,
        "time_resolution": "15min" if source == "panel_15min" else bundle.time_resolution,
        "layout_kind": bundle.layout_kind,
        "split_strategy": bundle.split_strategy,
        "normalization": {
            "method": "zscore",
            "fit_split": "train",
            "apply_to_inputs": True,
        },
        "units": bundle.units,
    }
    if original_masks is not None:
        metadata["derived_from"] = "panel"
        metadata["interpolation"] = {
            "method": "linear",
            "applied_within_split": True,
            "original_mask_file_shape": "[time]",
        }

    _write_json(root / "metadata.json", metadata)


def _verify_source(dataset_root: Path, source: str) -> LoadedDataset:
    return load_dataset_root(dataset_root / source, source)


def _summarize_source(
    dataset_name: str,
    source: str,
    root: Path,
    loaded: LoadedDataset,
) -> BuiltBenchmarkSource:
    split_shapes = {
        split_name: tuple(array.shape)
        for split_name, array in loaded.splits.items()
    }
    original_mask_shapes: dict[str, tuple[int, ...]] | None = None
    if loaded.original_masks is not None:
        original_mask_shapes = {
            split_name: tuple(mask.shape)
            for split_name, mask in loaded.original_masks.items()
        }
    return BuiltBenchmarkSource(
        dataset_name=dataset_name,
        source=source,
        root=root / source,
        split_shapes=split_shapes,
        original_mask_shapes=original_mask_shapes,
    )


def build_benchmark_dataset(
    *,
    dataset_name: str,
    input_csv: str | Path,
    output_root: str | Path,
    include_15min: bool = True,
) -> BenchmarkBuildResult:
    normalized_name = dataset_name.strip().lower()
    if normalized_name not in SUPPORTED_BENCHMARK_DATASETS:
        raise BenchmarkBuildError(
            f"dataset_name must be one of {sorted(SUPPORTED_BENCHMARK_DATASETS)}."
        )

    parsed = _read_csv_table(Path(input_csv))
    bundle, split_fn = _build_hourly_bundle(normalized_name, parsed)
    dataset_root = Path(output_root) / normalized_name
    dataset_root.mkdir(parents=True, exist_ok=True)

    hourly_splits = _slice_splits(bundle.values, split_fn)
    _write_panel_root(
        dataset_root / "panel",
        source="panel",
        bundle=bundle,
        splits=hourly_splits,
        original_masks=None,
    )

    sources: dict[str, BuiltBenchmarkSource] = {}
    hourly_loaded = _verify_source(dataset_root, "panel")
    sources["panel"] = _summarize_source(
        normalized_name,
        "panel",
        dataset_root,
        hourly_loaded,
    )

    if include_15min:
        dense_splits, original_masks = _build_15min_splits(hourly_splits)
        _write_panel_root(
            dataset_root / "panel_15min",
            source="panel_15min",
            bundle=bundle,
            splits=dense_splits,
            original_masks=original_masks,
        )
        dense_loaded = _verify_source(dataset_root, "panel_15min")
        sources["panel_15min"] = _summarize_source(
            normalized_name,
            "panel_15min",
            dataset_root,
            dense_loaded,
        )

    return BenchmarkBuildResult(
        dataset_name=normalized_name,
        dataset_root=dataset_root,
        sources=sources,
    )
