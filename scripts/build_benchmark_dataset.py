#!/usr/bin/env python3
"""Build or verify public benchmark datasets under the panel data contract."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tsbench.data import (  # noqa: E402
    SUPPORTED_BENCHMARK_DATASETS,
    build_benchmark_dataset,
    load_dataset_root,
)


def _build_command(args: argparse.Namespace) -> int:
    result = build_benchmark_dataset(
        dataset_name=args.dataset,
        input_csv=args.input,
        output_root=args.output_root,
        include_15min=not args.hourly_only,
    )
    payload: dict[str, Any] = {
        "dataset_name": result.dataset_name,
        "dataset_root": str(result.dataset_root),
        "sources": {
            name: {
                "root": str(source.root),
                "split_shapes": source.split_shapes,
                "original_mask_shapes": source.original_mask_shapes,
            }
            for name, source in result.sources.items()
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _check_command(args: argparse.Namespace) -> int:
    dataset_root = Path(args.output_root) / args.dataset
    sources = [args.source] if args.source is not None else ["panel", "panel_15min"]
    payload: dict[str, Any] = {
        "dataset_name": args.dataset,
        "dataset_root": str(dataset_root),
        "sources": {},
    }
    for source in sources:
        try:
            loaded = load_dataset_root(dataset_root / source, source)
        except Exception as exc:  # pragma: no cover - exercised in CLI use
            payload["sources"][source] = {"error": str(exc)}
            continue
        payload["sources"][source] = {
            "metadata": loaded.metadata,
            "split_shapes": {
                split_name: list(array.shape)
                for split_name, array in loaded.splits.items()
            },
            "original_mask_shapes": (
                None
                if loaded.original_masks is None
                else {
                    split_name: list(mask.shape)
                    for split_name, mask in loaded.original_masks.items()
                }
            ),
        }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build or verify ETTh1/ETTh2/Traffic panel benchmark roots."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build")
    build_parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(SUPPORTED_BENCHMARK_DATASETS),
    )
    build_parser.add_argument("--input", required=True)
    build_parser.add_argument("--output-root", required=True)
    build_parser.add_argument(
        "--hourly-only",
        action="store_true",
        help="Build only the hourly panel root and skip panel_15min.",
    )
    build_parser.set_defaults(func=_build_command)

    check_parser = subparsers.add_parser("check")
    check_parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(SUPPORTED_BENCHMARK_DATASETS),
    )
    check_parser.add_argument("--output-root", required=True)
    check_parser.add_argument(
        "--source",
        choices=["panel", "panel_15min"],
        default=None,
        help="When omitted, verify both panel and panel_15min roots.",
    )
    check_parser.set_defaults(func=_check_command)
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
