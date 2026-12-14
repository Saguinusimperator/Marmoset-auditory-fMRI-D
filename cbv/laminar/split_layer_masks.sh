#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    printf 'Usage: bash %s LAYER_LABEL_IMAGE OUTPUT_DIR [LAYER_COUNT=20]\n' "$0" >&2
    exit 2
fi

# Inputs: an integer layer-label image and the destination for binary masks.
layer_image=$1
output_dir=$2
layer_count=${3:-20}

if [[ -e "$output_dir" ]]; then
    printf 'Choose a fresh output directory: %s\n' "$output_dir" >&2
    exit 1
fi
mkdir -p "$output_dir"

for ((layer=1; layer<=layer_count; layer++)); do
    printf -v layer_name 'layer_%02d_mask.nii.gz' "$layer"
    3dcalc -a "$layer_image" -expr "equals(a,$layer)" \
        -prefix "$output_dir/$layer_name"
done
