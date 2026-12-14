"""Descriptive BOLD model searchlight: 0.4-mm grid, 1.2-mm radius, >=15 voxels.

Uses prepared animal condition images. --spatial-scale is the header-distance
to physical-distance factor (6 for the original enlarged headers, 1 for mm).
Positive displayed differences mean modification-model correspondence is higher.
"""

import argparse
from pathlib import Path
import numpy as np
from nibabel.processing import resample_from_to
from bold_analysis_common import animal_inputs, image_data, save_image
from bold_roi_rsa import model_vectors, UPPER
import nibabel as nib


def score(brain, model):
    """Original rank-biserial correspondence; pairwise ties contribute zero."""
    low, high = brain[model == 0], brain[model == 1]
    return float(np.sign(high[:, None] - low[None, :]).mean())


def sphere_offsets(radius_mm, voxel_mm):
    extent = np.ceil(radius_mm / voxel_mm).astype(int)
    offsets = np.stack(np.meshgrid(*[np.arange(-n, n+1) for n in extent], indexing='ij'), axis=-1).reshape(-1, 3)
    return offsets[np.sum((offsets * voxel_mm) ** 2, axis=1) <= radius_mm**2 + 1e-12]


def local_maps(patterns, valid, atlas, offsets, minimum):
    union = np.isin(atlas, range(34, 58))
    centers = union & ~np.isin(atlas, (55, 56)) & valid
    maps = np.full((3, *atlas.shape), np.nan, dtype=np.float32)
    counts = np.zeros(atlas.shape, dtype=np.float32)
    models = model_vectors()
    for center in np.argwhere(centers):
        pos = center + offsets
        pos = pos[np.all((pos >= 0) & (pos < np.array(atlas.shape)), axis=1)]
        pos = pos[union[tuple(pos.T)] & valid[tuple(pos.T)]]
        if len(pos) < minimum:
            continue
        local = patterns[(slice(None), *pos.T)]
        if not np.isfinite(local).all() or np.any(local.std(axis=1) <= 0):
            continue
        brain = (1 - np.corrcoef(local))[UPPER]
        if not np.isfinite(brain).all():
            continue
        call, modification = [score(brain, model) for model in models]
        maps[(slice(None), *center)] = (call, modification, modification-call)
        counts[tuple(center)] = len(pos)
    return maps, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-dir', required=True, type=Path)
    parser.add_argument('--atlas', required=True, type=Path, help='MBM subarea atlas, labels 34-57')
    parser.add_argument('--reference', required=True, type=Path, help='Isotropic reference image on the intended 0.4-mm physical grid')
    parser.add_argument('--spatial-scale', required=True, type=float)
    parser.add_argument('--radius-mm', type=float, default=1.2)
    parser.add_argument('--min-voxels', type=int, default=15)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    target = nib.load(str(args.reference))
    voxel_mm = np.asarray(target.header.get_zooms()[:3]) / args.spatial_scale
    if not np.allclose(voxel_mm, .4):
        parser.error('The reference must have 0.4-mm physical isotropic voxels')
    atlas = np.rint(resample_from_to(nib.load(str(args.atlas)), target, order=0).get_fdata()).astype(int)
    offsets = sphere_offsets(args.radius_mm, voxel_mm)
    names = ('s_call', 's_modification', 's_modification_minus_call')
    all_maps = []
    for animal, path in animal_inputs(args.prepared_dir):
        image, data = image_data(path)
        _, valid = image_data(args.prepared_dir / f'{animal}_valid.nii.gz', image)
        # Prepared validity removes features constant across the original session samples.
        valid = (valid > 0) & np.isfinite(data).all(axis=3)
        coverage = resample_from_to(nib.Nifti1Image(valid.astype(float), image.affine), target, order=1).get_fdata()
        patterns = np.stack([resample_from_to(nib.Nifti1Image(np.where(valid, data[..., i], 0), image.affine),
                                             target, order=1).get_fdata() for i in range(8)])
        target_valid = (coverage >= .999) & np.isfinite(patterns).all(axis=0)
        maps, counts = local_maps(patterns, target_valid, atlas, offsets, args.min_voxels)
        all_maps.append(maps)
        for name, volume in zip(names, maps):
            save_image(volume, target, args.output_dir / f'{animal}_{name}.nii.gz')
        save_image(counts, target, args.output_dir / f'{animal}_neighborhood_voxels.nii.gz')
    stack = np.stack(all_maps)
    common = np.isfinite(stack).all(axis=(0, 1))
    group = np.where(common[None], stack.mean(axis=0), np.nan)
    for name, volume in zip(names, group):
        save_image(volume, target, args.output_dir / f'group_{name}.nii.gz')
    save_image(common, target, args.output_dir / 'group_common_centers.nii.gz')


if __name__ == '__main__':
    main()
