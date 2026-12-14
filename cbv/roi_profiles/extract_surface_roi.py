"""
Extract one or more ROI labels from cluster_mask_*.func.gii and save as a binary mask.

Usage:
  python3 extract_roi_mask.py -i cluster_mask_left_*.func.gii -r 5 -o mask_roi_3_left.func.gii
  python3 extract_roi_mask.py -i cluster_mask_left_*.func.gii -r 2 4 -o mask_roi_2_4_left.func.gii
"""

import argparse
import copy
import sys
from typing import List, Optional

import numpy as np

try:
    import nibabel as nib
except ImportError:
    sys.exit("Error: nibabel is not installed. Please run: pip install nibabel")


def infer_structure(input_path: str) -> Optional[str]:
    lower = input_path.lower()
    if "left" in lower or "cortexleft" in lower or ".lh." in lower or "_l." in lower:
        return "CortexLeft"
    if "right" in lower or "cortexright" in lower or ".rh." in lower or "_r." in lower:
        return "CortexRight"
    return None


def ensure_structure_meta(img: nib.gifti.GiftiImage, input_path: str) -> None:
    if img.meta.get("AnatomicalStructurePrimary"):
        return

    structure = infer_structure(input_path)
    if structure is not None:
        img.meta["AnatomicalStructurePrimary"] = structure


def extract_mask(input_path: str, roi_labels: List[int], output_path: str) -> None:
    g = nib.load(input_path)
    data = np.asarray(g.darrays[0].data)

    unique_vals = np.unique(data[data != 0]).astype(int).tolist()
    print(f"Input file: {input_path}")
    print(f"Non-zero labels in file: {unique_vals}")

    mask = np.zeros(data.shape, dtype=np.float32)
    for label in roi_labels:
        mask[data == label] = 1.0

    print(f"Extract labels {roi_labels}, selected vertices: {int(mask.sum())}")
    if mask.sum() == 0:
        print("Warning: mask is empty. Check whether --roi matches labels in the input file.")

    out_img = copy.deepcopy(g)
    out_img.darrays[0].data = mask.astype(np.float32)
    out_img.darrays[0].datatype = nib.nifti1.data_type_codes['NIFTI_TYPE_FLOAT32']
    ensure_structure_meta(out_img, input_path)

    nib.save(out_img, output_path)
    print(f"Saved: {output_path}")


def build_default_output(input_path: str, roi_labels: List[int]) -> str:
    base = input_path.replace('.func.gii', '')
    label_str = '_'.join(str(label) for label in roi_labels)
    return f"{base}_roi{label_str}.func.gii"


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Extract ROI labels from a cluster_mask func.gii file.'
    )
    parser.add_argument(
        '--input', '-i', required=True,
        help='Input .func.gii file path'
    )
    parser.add_argument(
        '--roi', '-r', nargs='+', type=int, required=True,
        help='One or more ROI labels to extract, e.g. --roi 5 or --roi 3 5'
    )
    parser.add_argument(
        '--out', '-o', default=None,
        help='Output .func.gii path; if omitted, a default name is generated automatically.'
    )
    args = parser.parse_args()

    output_path = args.out if args.out else build_default_output(args.input, args.roi)
    extract_mask(args.input, args.roi, output_path)


if __name__ == '__main__':
    main()
