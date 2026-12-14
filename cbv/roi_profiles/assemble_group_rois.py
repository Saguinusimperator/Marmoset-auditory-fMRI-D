#!/usr/bin/env python3
"""Assign explicit source labels to named ROI IDs, preserving disjoint ROIs."""
import argparse
import copy
from pathlib import Path
import nibabel as nib
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hemi', required=True, choices=['left', 'right'])
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--roi', action='append', nargs=3, required=True,
                        metavar=('SOURCE_GIFTI', 'SOURCE_LABEL', 'ROI_ID'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    combined = None
    template = None
    used_ids = set()
    for source, source_label, roi_id in args.roi:
        roi_id, source_label = int(roi_id), int(source_label)
        if roi_id <= 0 or roi_id in used_ids:
            raise ValueError('Supply distinct positive ROI IDs.')
        used_ids.add(roi_id)
        image = nib.load(source)
        data = np.asarray(image.darrays[0].data)
        selected = data == source_label
        if not np.any(selected):
            raise ValueError(f'Source label {source_label} is absent from {source}')
        if combined is None:
            combined = np.zeros(data.shape, dtype=np.float32)
            template = image
        if data.shape != combined.shape:
            raise ValueError('All ROI sources must use the same surface vertices.')
        if np.any((combined != 0) & selected):
            raise ValueError(f'ROI {roi_id} overlaps an earlier ROI.')
        values = np.zeros(data.shape, dtype=np.float32)
        values[selected] = roi_id
        combined[selected] = roi_id
        write_metric(image, values, args.output_dir / f'{args.hemi}_roi_{roi_id}.func.gii')
    write_metric(template, combined, args.output_dir / f'{args.hemi}_all_roi_labels.func.gii')


def write_metric(template, values, output):
    image = copy.deepcopy(template)
    image.darrays = [nib.gifti.GiftiDataArray(values.astype(np.float32), intent='NIFTI_INTENT_NORMAL')]
    nib.save(image, output)


if __name__ == '__main__':
    main()
