"""Copy a searchlight effect/support pair into the surface coordinate frame.

--native-reference and --surface-reference must represent the SAME voxel array,
with analysis and surface-coordinate headers respectively. Their affine mapping
replaces the original fixed sixfold scaling and cropped-template origin shift.
No interpolation is performed here.
"""

import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
from bold_analysis_common import image_data, save_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('effect', 'support', 'native-reference', 'surface-reference', 'output-dir'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    effect, values = image_data(args.effect)
    _, support = image_data(args.support, effect)
    native = nib.load(str(args.native_reference))
    surface = nib.load(str(args.surface_reference))
    if native.shape[:3] != surface.shape[:3]:
        raise ValueError('The two coordinate references must describe the same voxel array')
    affine = surface.affine @ np.linalg.inv(native.affine) @ effect.affine
    reference = nib.Nifti1Image(np.zeros(effect.shape, dtype=np.uint8), affine)
    save_image(np.where(support > 0, values, 0), reference, args.output_dir / 'effect.nii.gz')
    save_image(support > 0, reference, args.output_dir / 'support.nii.gz')


if __name__ == '__main__':
    main()
