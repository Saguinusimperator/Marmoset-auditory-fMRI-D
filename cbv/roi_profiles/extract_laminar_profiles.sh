#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 8 ]]; then
    printf 'Usage: bash %s LAYER_SURFACE_DIR ROI_MASK_DIR SUBJECT HEMISPHERE CONTRAST_ID OUTPUT_TSV LAYER_COUNT ROI_ID...\n' "$0" >&2
    exit 2
fi

# Inputs: LAYER_SURFACE_DIR is the output of laminar/project_layers_to_surface.sh.
layer_surface_dir=$1
roi_mask_dir=$2
subject=$3
hemisphere=$4
contrast_id=$5
output_tsv=$6
layer_count=$7
shift 7
roi_ids=("$@")

if [[ -e "$output_tsv" ]]; then
    printf 'Choose a fresh output file: %s\n' "$output_tsv" >&2
    exit 1
fi
mkdir -p "$(dirname -- "$output_tsv")"
printf 'subj\tROI_Name\tcon_idx\tlayer_idx\tmean_value\n' > "$output_tsv"
for roi_id in "${roi_ids[@]}"; do
    roi_file="$roi_mask_dir/${hemisphere}_roi_${roi_id}.func.gii"
    for ((layer=1; layer<=layer_count; layer++)); do
        printf -v stem 'layer_%02d' "$layer"
        mean_value=$(wb_command -metric-stats "$layer_surface_dir/${stem}.func.gii" \
            -reduce MEAN -roi "$roi_file")
        printf '%s\troi_%s\t%s\t%s\t%s\n' \
            "$subject" "$roi_id" "$contrast_id" "$layer" "$mean_value" >> "$output_tsv"
    done
done
