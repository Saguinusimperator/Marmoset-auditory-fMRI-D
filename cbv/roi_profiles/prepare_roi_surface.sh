#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 5 || $# -gt 7 ]]; then
    printf 'Usage: bash %s PREPARED_TMAP WHITE_SURFACE PIAL_SURFACE T_THRESHOLD OUTPUT_DIR [MIN_AREA=0.2] [SMOOTH_SIGMA=0.2]\n' "$0" >&2
    exit 2
fi

# Inputs and study settings, for one subject/group and one hemisphere.
tmap=$1
white_surface=$2
pial_surface=$3
t_threshold=$4
output_dir=$5
minimum_area=${6:-0.2}
smooth_sigma=${7:-0.2}

if [[ -e "$output_dir" ]]; then
    printf 'Choose a fresh output directory: %s\n' "$output_dir" >&2
    exit 1
fi
mkdir -p "$output_dir"
fslmaths "$tmap" -mul -1 "$output_dir/cbv_tmap.nii.gz"
wb_command -volume-to-surface-mapping "$output_dir/cbv_tmap.nii.gz" \
    "$pial_surface" "$output_dir/surface_metric.func.gii" \
    -ribbon-constrained "$white_surface" "$pial_surface"
wb_command -metric-find-clusters "$pial_surface" "$output_dir/surface_metric.func.gii" \
    "$t_threshold" "$minimum_area" "$output_dir/cluster_labels.func.gii"
wb_command -metric-math 'data * (mask > 0)' "$output_dir/clustered_metric.func.gii" \
    -var data "$output_dir/surface_metric.func.gii" -var mask "$output_dir/cluster_labels.func.gii"
wb_command -metric-smoothing "$pial_surface" "$output_dir/clustered_metric.func.gii" \
    "$smooth_sigma" "$output_dir/smoothed_clustered_metric.func.gii"
