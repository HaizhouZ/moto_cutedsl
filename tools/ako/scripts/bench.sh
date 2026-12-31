#!/bin/bash
# AKO4ALL benchmark wrapper for moto_cutedsl FlatBcr + AMK MegakernelRunner
# Usage: bash tools/ako/scripts/bench.sh [label]
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
AKO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$AKO_DIR/../.." && pwd)"

LABEL="${1:-}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_TMP="$AKO_DIR/_bench_output.txt"

set +e
uv --directory "$REPO_ROOT" run --no-sync python "$AKO_DIR/bench_flat_bcr.py" 2>&1 | tee "$OUTPUT_TMP"
BENCH_EXIT=${PIPESTATUS[0]}
set -e

if [ -n "$LABEL" ]; then
    TRAJ_DIR="$AKO_DIR/trajectory/${TIMESTAMP}_${LABEL}"
else
    TRAJ_DIR="$AKO_DIR/trajectory/${TIMESTAMP}"
fi
mkdir -p "$TRAJ_DIR"
[ -f "$OUTPUT_TMP" ] && mv "$OUTPUT_TMP" "$TRAJ_DIR/output.txt"
cp "$AKO_DIR/bench_flat_bcr.py" "$TRAJ_DIR/"
echo "Trajectory saved to: $TRAJ_DIR"

exit "$BENCH_EXIT"
