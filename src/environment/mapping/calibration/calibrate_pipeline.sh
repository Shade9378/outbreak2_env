#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LOG_SCRIPT="$SCRIPT_DIR/calibrate_log.py"
FIT_SCRIPT="$SCRIPT_DIR/calibrate_fit.py"

PYTHON="python"
GRID_WIDTH="64"
GRID_HEIGHT="64"
APPEND="0"

usage() {
    cat <<EOF
Usage:
  bash src/environment/mapping/calibration/calibrate_pipeline.sh \\
    --points-file <calibration_points.json> \\
    --output-file <calibration.json> \\
    [--grid-width <int>] \\
    [--grid-height <int>] \\
    [--python <python_exe>] \\
    [--append]

Example:
  bash src/environment/mapping/calibration/calibrate_pipeline.sh \\
    --points-file data/calibrations/1_wild_things/1_near_zoo_calibration_points.json \\
    --output-file data/calibrations/1_wild_things/1_near_zoo_calibration.json

Example with venv Python:
  bash src/environment/mapping/calibration/calibrate_pipeline.sh \\
    --python .venv/Scripts/python.exe \\
    --points-file data/calibrations/1_wild_things/1_near_zoo_calibration_points.json \\
    --output-file data/calibrations/1_wild_things/1_near_zoo_calibration.json

Append mode:
  bash src/environment/mapping/calibration/calibrate_pipeline.sh \\
    --points-file data/maps/1_wild_things/calibrations/1_wild_things/1_near_zoo_calibration_points.json \\
    --output-file data/calibrations/1_wild_things/1_near_zoo_calibration.json \\
    --append
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --points-file)
            POINTS_FILE="$2"
            shift 2
            ;;
        --output-file)
            OUTPUT_FILE="$2"
            shift 2
            ;;
        --grid-width)
            GRID_WIDTH="$2"
            shift 2
            ;;
        --grid-height)
            GRID_HEIGHT="$2"
            shift 2
            ;;
        --python)
            PYTHON="$2"
            shift 2
            ;;
        --append)
            APPEND="1"
            shift 1
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1"
            echo
            usage
            exit 1
            ;;
    esac
done

if [[ -z "${POINTS_FILE:-}" ]]; then
    echo "Missing required argument: --points-file"
    echo
    usage
    exit 1
fi

if [[ -z "${OUTPUT_FILE:-}" ]]; then
    echo "Missing required argument: --output-file"
    echo
    usage
    exit 1
fi

if [[ ! -f "$LOG_SCRIPT" ]]; then
    echo "Missing log script: $LOG_SCRIPT"
    exit 1
fi

if [[ ! -f "$FIT_SCRIPT" ]]; then
    echo "Missing fit script: $FIT_SCRIPT"
    exit 1
fi

mkdir -p "$(dirname "$POINTS_FILE")"
mkdir -p "$(dirname "$OUTPUT_FILE")"

echo "============================================================"
echo "Calibration pipeline"
echo "============================================================"
echo "Python:       $PYTHON"
echo "Log script:   $LOG_SCRIPT"
echo "Fit script:   $FIT_SCRIPT"
echo "Points file:  $POINTS_FILE"
echo "Output file:  $OUTPUT_FILE"
echo "Grid size:    ${GRID_WIDTH}x${GRID_HEIGHT}"
echo "Append:       $APPEND"
echo "============================================================"
echo

echo "Step 1: Run calibration logger"
echo
echo "In the logger:"
echo "  s = save current point"
echo "  q = quit logging and continue to fitting"
echo

LOG_ARGS=(
    "$POINTS_FILE"
    --grid-width "$GRID_WIDTH"
    --grid-height "$GRID_HEIGHT"
)

if [[ "$APPEND" == "1" ]]; then
    LOG_ARGS+=(--append)
fi

"$PYTHON" "$LOG_SCRIPT" "${LOG_ARGS[@]}"

echo
echo "Step 2: Check calibration points"
echo

if [[ ! -f "$POINTS_FILE" ]]; then
    echo "Calibration points file was not created:"
    echo "  $POINTS_FILE"
    exit 1
fi

POINT_COUNT=$("$PYTHON" - "$POINTS_FILE" <<'PY'
import json
import sys

points_file = sys.argv[1]

with open(points_file, "r", encoding="utf-8") as f:
    points = json.load(f)

print(len(points))
PY
)

echo "Calibration points found: $POINT_COUNT"

if [[ "$POINT_COUNT" -lt 3 ]]; then
    echo "Need at least 3 calibration points for affine calibration."
    echo "Run the logger again and collect more points."
    exit 1
fi

echo
echo "Step 3: Fit calibration"
echo

"$PYTHON" "$FIT_SCRIPT" \
    "$POINTS_FILE" \
    "$OUTPUT_FILE" \
    --grid-width "$GRID_WIDTH" \
    --grid-height "$GRID_HEIGHT"

echo
echo "============================================================"
echo "Calibration complete."
echo "Output file:"
echo "  $OUTPUT_FILE"
echo "============================================================"
