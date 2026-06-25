from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from tsbench.data.benchmark_builder import (
    ETT_VARIABLES,
    build_benchmark_dataset,
)

PANEL_IDS = ["panel_0", "panel_1", "panel_2", "panel_3"]
PANEL_FEATURES = [
    "feature_0",
    "feature_1",
    "feature_2",
    "feature_3",
    "feature_4",
    "feature_5",
    "feature_6",
    "feature_7",
    "time_feature_0",
    "time_feature_1",
    "time_feature_2",
    "time_feature_3",
    "time_feature_4",
]
ETT_TRAIN_LENGTH = 12 * 30 * 24
ETT_VAL_LENGTH = 4 * 30 * 24
ETT_TEST_LENGTH = 4 * 30 * 24
ETT_TOTAL_LENGTH = ETT_TRAIN_LENGTH + ETT_VAL_LENGTH + ETT_TEST_LENGTH


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def create_synthetic_data_root(base_path: Path) -> Path:
    data_root = base_path / "synthetic_data"
    data_root.mkdir(parents=True, exist_ok=True)
    create_panel_fixture(data_root / "panel", source="panel")
    create_panel_fixture(data_root / "panel_15min", source="panel_15min")
    create_panel_fixture(
        data_root / "panel_15min_cubic",
        source="panel_15min_cubic",
    )
    create_grid_fixture(data_root / "grid")
    return data_root


def create_panel_fixture(
    dataset_root: Path,
    source: str,
    *,
    shapes: dict[str, int] | None = None,
) -> None:
    dataset_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    split_shapes = shapes or {"train": 72, "val": 56, "test": 56}
    for split_name, time_length in split_shapes.items():
        array = rng.normal(
            loc=5.0,
            scale=2.0,
            size=(time_length, len(PANEL_IDS), len(PANEL_FEATURES)),
        )
        np.save(dataset_root / f"{split_name}.npy", array)
        if source in {"panel_15min", "panel_15min_cubic"}:
            mask = np.array(
                [(index % 2) == 0 for index in range(time_length)],
                dtype=bool,
            )
            np.save(dataset_root / f"{split_name}_original_mask.npy", mask)

    _write_json(
        dataset_root / "metadata.json",
        {
            "source": source,
            "panels": PANEL_IDS,
            "variables": PANEL_FEATURES,
            "time_resolution": (
                "15min" if source in {"panel_15min", "panel_15min_cubic"} else "1h"
            ),
            "units": {
                name: f"unit_{index}"
                for index, name in enumerate(PANEL_FEATURES)
            },
        },
    )


def create_grid_fixture(dataset_root: Path) -> None:
    dataset_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    shapes = {"train": 48, "val": 36, "test": 36}
    for split_name, time_length in shapes.items():
        array = rng.normal(loc=1.0, scale=0.5, size=(time_length, 5, 9, 9))
        np.save(dataset_root / f"{split_name}.npy", array)


def create_etth_raw_fixture(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", *ETT_VARIABLES])
        for index in range(ETT_TOTAL_LENGTH):
            if index < ETT_TRAIN_LENGTH:
                segment_offset = 0.0
            elif index < ETT_TRAIN_LENGTH + ETT_VAL_LENGTH:
                segment_offset = 100.0
            else:
                segment_offset = 200.0
            row = [
                f"t{index:05d}",
                *[
                    segment_offset + feature_index + (index % 24) / 24.0
                    for feature_index in range(len(ETT_VARIABLES))
                ],
            ]
            writer.writerow(row)


def create_traffic_raw_fixture(
    csv_path: Path,
    *,
    time_length: int = 120,
    sensor_count: int = 6,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sensor_names = [f"sensor_{index}" for index in range(sensor_count)]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", *sensor_names])
        for index in range(time_length):
            if index < int(time_length * 0.7):
                segment_offset = 0.0
            elif index < time_length - int(time_length * 0.2):
                segment_offset = 50.0
            else:
                segment_offset = 100.0
            row = [
                f"t{index:05d}",
                *[
                    segment_offset + sensor_index + (index % 12) / 12.0
                    for sensor_index in range(sensor_count)
                ],
            ]
            writer.writerow(row)


def create_benchmark_dataset_root(
    base_path: Path,
    dataset_name: str,
    *,
    include_15min: bool = True,
) -> Path:
    benchmark_root = base_path / "benchmarks"
    raw_dir = base_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    normalized_name = dataset_name.lower()
    if normalized_name in {"etth1", "etth2"}:
        raw_path = raw_dir / f"{normalized_name}.csv"
        create_etth_raw_fixture(raw_path)
    elif normalized_name == "traffic":
        raw_path = raw_dir / "traffic.csv"
        create_traffic_raw_fixture(raw_path)
    else:  # pragma: no cover - helper misuse
        raise ValueError(f"Unsupported synthetic benchmark dataset: {dataset_name}")

    build_benchmark_dataset(
        dataset_name=normalized_name,
        input_csv=raw_path,
        output_root=benchmark_root,
        include_15min=include_15min,
    )
    return benchmark_root / normalized_name
