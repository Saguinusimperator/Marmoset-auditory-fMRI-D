#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 5 || $# -gt 6 ]]; then
    printf 'Usage: bash %s LAYER_VOLUME_DIR MASK_DIR WHITE_SURFACE PIAL_SURFACE OUTPUT_DIR [LAYER_COUNT=20]\n' "$0" >&2
    exit 2
fi

# Inputs: surfaces and volume inputs from the same hemisphere and space.
layer_volume_dir=$1
mask_dir=$2
white_surface=$3
pial_surface=$4
output_dir=$5
layer_count=${6:-20}

if [[ -e "$output_dir" ]]; then
    printf 'Choose a fresh output directory: %s\n' "$output_dir" >&2
    exit 1
fi
mkdir -p "$output_dir"

for ((layer=1; layer<=layer_count; layer++)); do
    printf -v stem 'layer_%02d' "$layer"
    wb_command -volume-to-surface-mapping \
        "$layer_volume_dir/${stem}.nii.gz" "$pial_surface" \
        "$output_dir/${stem}.func.gii" \
        -ribbon-constrained "$white_surface" "$pial_surface" \
        -volume-roi "$mask_dir/${stem}_mask.nii.gz"
done
