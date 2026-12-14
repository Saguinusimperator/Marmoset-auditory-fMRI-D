"""Voxelwise and 24-ROI 2x4 repeated-measures BOLD ANOVA.

Uses prepare_bold_conditions outputs. Animal-level group inference averages
sessions within animal; individual-animal inference treats sessions as subjects.
Interaction maps use uncorrected p<0.01 and the animal-by-interaction error.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import f as f_distribution
from bold_analysis_common import (animal_inputs, image_data, save_image,
                                  effect_weights, effect_f, ROI_IDS, CONDITIONS, region)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-dir', required=True, type=Path)
    parser.add_argument('--atlas', required=True, type=Path, help='MBM v3.0.1 subarea labels 34-57, matching the model grid')
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    reference, mask = image_data(args.prepared_dir / 'common_brain_mask.nii.gz')
    mask = mask > 0
    _, atlas = image_data(args.atlas, reference)
    roi_masks = [mask & (atlas == roi) for roi in ROI_IDS]
    if any(not m.any() for m in roi_masks):
        raise ValueError('Each of the 24 ROIs must have voxels in the common brain mask')
    inputs = animal_inputs(args.prepared_dir)
    arrays, condition_rows, roi_rows, summary = [], [], [], []
    interaction = effect_weights()['call_modification_interaction']
    for animal, path in inputs:
        _, data = image_data(path, reference)
        arrays.append(data[mask].T)
        session_paths = sorted((args.prepared_dir / 'sessions' / animal).glob('*_conditions.nii.gz'))
        session_roi = []
        for session in session_paths:
            _, values = image_data(session, reference)
            means = np.stack([values[m].mean(axis=0) for m in roi_masks], axis=1)
            session_roi.append(means)
            for i, roi in enumerate(ROI_IDS):
                for j, condition in enumerate(CONDITIONS):
                    condition_rows.append(dict(animal=animal, session=session.name.removesuffix('_conditions.nii.gz'),
                                               roi_id=roi, group=region(roi), condition=condition,
                                               mean_beta=means[j, i]))
        if len(session_roi) > 1:
            f, df1, df2 = effect_f(np.stack(session_roi), interaction)
            roi_rows.extend(dict(analysis='within_animal', animal=animal, roi_id=roi,
                                 group=region(roi), f=f[i], df1=df1, df2=df2,
                                 p_uncorrected=f_distribution.sf(f[i], df1, df2))
                            for i, roi in enumerate(ROI_IDS))
    values = np.stack(arrays)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, weights in effect_weights().items():
        f, df1, df2 = effect_f(values, weights)
        volume = np.full(mask.shape, np.nan)
        volume[mask] = f
        save_image(volume, reference, out / f'{name}_f.nii.gz')
        p = f_distribution.sf(f, df1, df2)
        if name == 'call_modification_interaction':
            selected = np.zeros(mask.shape, dtype=bool)
            selected[mask] = p < .01
            save_image(selected, reference, out / f'{name}_p01_mask.nii.gz')
        summary.append(dict(effect=name, df1=df1, df2=df2, n_animals=len(inputs), p_threshold=.01))
    animal_roi = np.stack([np.stack([a[:, m[mask]].mean(axis=1) for m in roi_masks], axis=1)
                           for a in arrays])
    f, df1, df2 = effect_f(animal_roi, interaction)
    roi_rows.extend(dict(analysis='group', animal='group', roi_id=roi, group=region(roi),
                         f=f[i], df1=df1, df2=df2,
                         p_uncorrected=f_distribution.sf(f[i], df1, df2))
                    for i, roi in enumerate(ROI_IDS))
    pd.DataFrame(condition_rows).to_csv(out / 'session_roi_condition_means.tsv', sep='\t', index=False)
    pd.DataFrame(roi_rows).to_csv(out / 'roi_interaction_statistics.tsv', sep='\t', index=False)
    pd.DataFrame(summary).to_csv(out / 'voxelwise_effect_degrees_of_freedom.tsv', sep='\t', index=False)


if __name__ == '__main__':
    main()
