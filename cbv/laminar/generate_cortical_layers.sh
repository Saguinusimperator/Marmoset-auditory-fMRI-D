#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    printf 'Usage: bash %s RIM_NII_GZ OUTPUT_DIR [LAYER_COUNT=20]\n' "$0" >&2
    exit 2
fi

# Inputs: the same calculation is used for each prepared hemisphere rim.
rim_image=$1
output_dir=$2
layer_count=${3:-20}

if [[ -e "$output_dir" ]]; then
    printf 'Choose a fresh output directory: %s\n' "$output_dir" >&2
    exit 1
fi
mkdir -p "$output_dir"
cp -- "$rim_image" "$output_dir/rim.nii.gz"

# Preserve the original LAYNII settings. The analysis uses equidistant labels.
LN2_LAYERS -rim "$output_dir/rim.nii.gz" -nr_layers "$layer_count" \
    -equidist -incl_borders -no_smooth

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bash "$script_dir/split_layer_masks.sh" \
    "$output_dir/rim_layers_equidist.nii.gz" "$output_dir/masks" "$layer_count"
