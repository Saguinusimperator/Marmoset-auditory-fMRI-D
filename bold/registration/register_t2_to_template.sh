#!/usr/bin/env bash
set -euo pipefail

# Inputs are skull-stripped T2 images with checked orientation and origins.
if [[ $# -ne 3 ]]; then
    printf 'Usage: bash %s WHOLE_T2 TEMPLATE_T2 OUTPUT_DIR\n' "$0" >&2
    exit 2
fi
whole_t2=$1
template_t2=$2
output_dir=$3

if [[ -e "$output_dir" ]]; then
    printf 'Choose a fresh output directory: %s\n' "$output_dir" >&2
    exit 1
fi
mkdir -p "$output_dir/t2_to_template"

# Whole-brain T2 -> common template: rigid + affine + deformable SyN.
antsRegistrationSyN.sh -d 3 -t s -f "$template_t2" -m "$whole_t2" \
    -o "$output_dir/t2_to_template/T2_whole_to_template_"
