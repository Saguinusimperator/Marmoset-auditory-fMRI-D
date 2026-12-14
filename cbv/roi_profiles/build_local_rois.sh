#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 8 ]]; then
    printf 'Usage: bash %s METRIC GRAYMID_SURFACE SEARCH_ROI_DIR SUBJECT HEMISPHERE RADIUS_MM OUTPUT_DIR ROI_ID...\n' "$0" >&2
    exit 2
fi

# Inputs: shared group or individual calculation; radius is explicitly supplied.
metric=$1
surface=$2
search_roi_dir=$3
subject=$4
hemisphere=$5
radius_mm=$6
output_dir=$7
shift 7
roi_ids=("$@")
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

if [[ -e "$output_dir" ]]; then
    printf 'Choose a fresh output directory: %s\n' "$output_dir" >&2
    exit 1
fi
mkdir -p "$output_dir/peak_tables" "$output_dir/peak_metrics" "$output_dir/roi_masks"
for roi_id in "${roi_ids[@]}"; do
    prefix="${subject}_${hemisphere}_roi_${roi_id}"
    python3 "$script_dir/pick_surface_peak.py" \
        --metric "$metric" --search-roi "$search_roi_dir/${hemisphere}_roi_${roi_id}.func.gii" \
        --output-seed-metric "$output_dir/peak_metrics/${prefix}_peak_vertex.func.gii" \
        --output-peak-tsv "$output_dir/peak_tables/${prefix}_peak.tsv"
done
python3 "$script_dir/build_competing_rois.py" \
    --surface "$surface" --peak-table-dir "$output_dir/peak_tables" \
    --search-roi-dir "$search_roi_dir" --subj "$subject" --hemi "$hemisphere" \
    --roi-ids "${roi_ids[@]}" --radius-mm "$radius_mm" \
    --output-dir "$output_dir/roi_masks" --output-combined "$output_dir/roi_labels.func.gii" \
    --output-summary-tsv "$output_dir/roi_summary.tsv"
