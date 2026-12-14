#!/usr/bin/env bash
set -euo pipefail
# Inputs: the effect/support volumes prepared in the surface coordinate frame.
if [[ $# -ne 5 ]]; then
    printf 'Usage: bash %s EFFECT SUPPORT WHITE_SURFACE PIAL_SURFACE OUTPUT_METRIC\n' "$0" >&2
    exit 2
fi
effect=$1
support=$2
white=$3
pial=$4
output=$5
mkdir -p "$(dirname -- "$output")"
wb_command -volume-to-surface-mapping "$effect" "$pial" "$output" \
    -ribbon-constrained "$white" "$pial" -volume-roi "$support"
