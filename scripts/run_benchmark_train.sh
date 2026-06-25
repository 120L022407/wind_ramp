#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/run_benchmark_train.sh <model> <resolution> <loss> <dataset> [--output-root PATH] [--dry-run]

Arguments:
  model       tfps | hcan
  resolution  hourly | 15min
  loss        baseline | facl | psloss
  dataset     etth1 | etth2 | traffic

Environment:
  TS_BENCHMARK_DATA_ROOT   Parent directory containing built dataset roots.
  PYTHON                   Python executable to use (default: python).

The script reads panel / variable selections from:
  ${TS_BENCHMARK_DATA_ROOT}/${dataset}/{panel|panel_15min}/metadata.json
and then delegates to the single training entry point scripts/train.py.
EOF
}

if [[ $# -lt 4 ]]; then
  usage
  exit 1
fi

MODEL="$1"
RESOLUTION="$2"
LOSS_KIND="$3"
DATASET="$4"
shift 4

OUTPUT_ROOT=""
DRY_RUN="false"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-root)
      if [[ $# -lt 2 ]]; then
        echo "--output-root requires a path." >&2
        exit 1
      fi
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

case "$MODEL" in
  tfps|hcan) ;;
  *)
    echo "Unsupported model: $MODEL" >&2
    exit 1
    ;;
esac

case "$RESOLUTION" in
  hourly)
    SOURCE="panel"
    CONFIG_STEM="benchmark_hourly_96_192"
    ;;
  15min)
    SOURCE="panel_15min"
    CONFIG_STEM="benchmark_15min_384_768"
    ;;
  *)
    echo "Unsupported resolution: $RESOLUTION" >&2
    exit 1
    ;;
esac

case "$LOSS_KIND" in
  baseline)
    LOSS_SUFFIX=""
    ;;
  facl)
    LOSS_SUFFIX="_facl"
    ;;
  psloss)
    LOSS_SUFFIX="_psloss"
    ;;
  *)
    echo "Unsupported loss kind: $LOSS_KIND" >&2
    exit 1
    ;;
esac

case "$DATASET" in
  etth1|etth2|traffic) ;;
  *)
    echo "Unsupported dataset: $DATASET" >&2
    exit 1
    ;;
esac

DATA_ROOT="${TS_BENCHMARK_DATA_ROOT:-data}"
METADATA_PATH="${DATA_ROOT}/${DATASET}/${SOURCE}/metadata.json"
CONFIG_PATH="config/${MODEL}/${CONFIG_STEM}${LOSS_SUFFIX}.yaml"
PYTHON_BIN="${PYTHON:-python}"

if [[ ! -f "$METADATA_PATH" ]]; then
  echo "Metadata file not found: $METADATA_PATH" >&2
  echo "Build the dataset first with scripts/build_benchmark_dataset.py." >&2
  exit 1
fi

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Config file not found: $CONFIG_PATH" >&2
  exit 1
fi

METADATA_FIELDS="$("$PYTHON_BIN" - "$METADATA_PATH" <<'PY'
import json
import sys
from pathlib import Path

metadata = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
keys = ["panels", "target_panels", "variables", "target_variables"]
print("|".join(",".join(metadata[key]) for key in keys))
PY
)"

IFS='|' read -r PANELS TARGET_PANELS INPUT_VARIABLES TARGET_VARIABLES <<< "$METADATA_FIELDS"

COMMAND=(
  "$PYTHON_BIN"
  "scripts/train.py"
  "--config"
  "$CONFIG_PATH"
)
if [[ -n "$OUTPUT_ROOT" ]]; then
  COMMAND+=("--output-root" "$OUTPUT_ROOT")
fi

if [[ "$DRY_RUN" == "true" ]]; then
  cat <<EOF
TS_BENCHMARK_DATA_ROOT=$DATA_ROOT
TS_BENCHMARK_DATASET=$DATASET
TS_BENCHMARK_PANELS=$PANELS
TS_BENCHMARK_TARGET_PANELS=$TARGET_PANELS
TS_BENCHMARK_INPUT_VARIABLES=$INPUT_VARIABLES
TS_BENCHMARK_TARGET_VARIABLES=$TARGET_VARIABLES
${COMMAND[*]}
EOF
  exit 0
fi

export TS_BENCHMARK_DATA_ROOT="$DATA_ROOT"
export TS_BENCHMARK_DATASET="$DATASET"
export TS_BENCHMARK_PANELS="$PANELS"
export TS_BENCHMARK_TARGET_PANELS="$TARGET_PANELS"
export TS_BENCHMARK_INPUT_VARIABLES="$INPUT_VARIABLES"
export TS_BENCHMARK_TARGET_VARIABLES="$TARGET_VARIABLES"

exec "${COMMAND[@]}"
