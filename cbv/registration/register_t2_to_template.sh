#!/usr/bin/env bash
set -euo pipefail

# Inputs are skull-stripped T2 images with checked orientation and origins.
if [[ $# -ne 4 ]]; then
    printf 'Usage: bash %s PARTIAL_T2 WHOLE_T2 TEMPLATE_T2 OUTPUT_DIR\n' "$0" >&2
    exit 2
fi
partial_t2=$1
whole_t2=$2
template_t2=$3
output_dir=$4

if [[ -e "$output_dir" ]]; then
    printf 'Choose a fresh output directory: %s\n' "$output_dir" >&2
    exit 1
fi
mkdir -p "$output_dir/part_to_whole_t" "$output_dir/t2_to_template"

# Partial T2 -> whole-brain T2: translation, as in the original code.
antsRegistrationSyN.sh -d 3 -t t -f "$whole_t2" -m "$partial_t2" \
    -o "$output_dir/part_to_whole_t/T2_part_to_whole_"

# Whole-brain T2 -> common template: rigid + affine + deformable SyN.
antsRegistrationSyN.sh -d 3 -t s -f "$template_t2" -m "$whole_t2" \
    -o "$output_dir/t2_to_template/T2_whole_to_template_"
