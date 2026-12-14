#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    printf 'Usage: bash %s FUNCTIONAL_IMAGE MASK_DIR OUTPUT_DIR [LAYER_COUNT=20]\n' "$0" >&2
    exit 2
fi

# Inputs: one spatially prepared functional image and its matching layer masks.
functional_image=$1
mask_dir=$2
output_dir=$3
layer_count=${4:-20}

if [[ -e "$output_dir" ]]; then
    printf 'Choose a fresh output directory: %s\n' "$output_dir" >&2
    exit 1
fi
mkdir -p "$output_dir"

for ((layer=1; layer<=layer_count; layer++)); do
    printf -v stem 'layer_%02d' "$layer"
    # Preserve the study's CBV sign convention and per-layer multiplication.
    3dcalc -a "$functional_image" -b "$mask_dir/${stem}_mask.nii.gz" \
        -expr '-1*a*b' -prefix "$output_dir/${stem}.nii.gz"
done
