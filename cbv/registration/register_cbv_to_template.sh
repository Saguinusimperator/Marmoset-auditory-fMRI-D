#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 8 ]]; then
    printf 'Usage: bash %s PARTIAL_T2 WHOLE_T2 TEMPLATE_T2 EPI_DIR MEAN_DIR REFERENCE_RUN OUTPUT_DIR RUN_ID...\n' "$0" >&2
    printf 'Include REFERENCE_RUN in RUN_ID...; other runs use rigid registration.\n' >&2
    exit 2
fi
partial_t2=$1
whole_t2=$2
template_t2=$3
epi_dir=$4
mean_dir=$5
reference_run=$6
output_dir=$7
shift 7
run_ids=("$@")

if [[ " ${run_ids[*]} " != *" $reference_run "* ]]; then
    printf 'Include the reference run in the explicit run list.\n' >&2
    exit 2
fi
if [[ -e "$output_dir" ]]; then
    printf 'Choose a fresh output directory: %s\n' "$output_dir" >&2
    exit 1
fi

fixed_image="$mean_dir/epi_${reference_run}_mean.nii.gz"
inputs=("$partial_t2" "$whole_t2" "$template_t2")
for run_id in "${run_ids[@]}"; do
    inputs+=("$epi_dir/epi_${run_id}.nii.gz" "$mean_dir/epi_${run_id}_mean.nii.gz")
done
for image in "${inputs[@]}"; do
    [[ -f "$image" ]] || { printf 'Required input: %s\n' "$image" >&2; exit 1; }
done

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bash "$script_dir/register_t2_to_template.sh" \
    "$partial_t2" "$whole_t2" "$template_t2" "$output_dir/anatomy"

mkdir -p "$output_dir/epi_down_mean_reg_standard_epi" \
    "$output_dir/epi_one_to_template" "$output_dir/mean_epi_one_to_template" \
    "$output_dir/mean_epi_one_to_sub_t2"

# Reference mean EPI -> partial T2: translation.
antsRegistrationSyN.sh -d 3 -t t -f "$partial_t2" -m "$fixed_image" \
    -o "$output_dir/epi_standard_to_part_"

for run_id in "${run_ids[@]}"; do
    mean_image="$mean_dir/epi_${run_id}_mean.nii.gz"
    run_chain=()
    if [[ "$run_id" != "$reference_run" ]]; then
        prefix="$output_dir/epi_down_mean_reg_standard_epi/epi_${run_id}_mean_to_standard_"
        antsRegistrationSyN.sh -d 3 -t r -f "$fixed_image" \
            -m "$mean_image" -o "$prefix"
        run_chain=(-t "${prefix}0GenericAffine.mat")
    fi

    # ANTs lists the last spatial mapping first. Apply each complete chain once.
    subject_chain=(
        -t "$output_dir/anatomy/part_to_whole_t/T2_part_to_whole_0GenericAffine.mat"
        -t "$output_dir/epi_standard_to_part_0GenericAffine.mat"
        "${run_chain[@]}"
    )
    template_chain=(
        -t "$output_dir/anatomy/t2_to_template/T2_whole_to_template_1Warp.nii.gz"
        -t "$output_dir/anatomy/t2_to_template/T2_whole_to_template_0GenericAffine.mat"
        "${subject_chain[@]}"
    )
    antsApplyTransforms -d 3 -e 0 -i "$mean_image" -r "$template_t2" \
        -o "$output_dir/mean_epi_one_to_template/epi_${run_id}_mean_to_template.nii.gz" \
        "${template_chain[@]}"
    antsApplyTransforms -d 3 -e 3 -i "$epi_dir/epi_${run_id}.nii.gz" -r "$template_t2" \
        -o "$output_dir/epi_one_to_template/epi_${run_id}_to_template.nii.gz" \
        "${template_chain[@]}"
    antsApplyTransforms -d 3 -e 0 -i "$mean_image" -r "$whole_t2" \
        -o "$output_dir/mean_epi_one_to_sub_t2/epi_${run_id}_mean_to_sub_t2.nii.gz" \
        "${subject_chain[@]}"
done
