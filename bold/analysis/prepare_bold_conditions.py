"""Pool callers in qualified session GLM contrasts, then average sessions per animal.

Supply --animal ID MODEL_DIR [MODEL_DIR ...] once per animal. Each MODEL_DIR
contains con_0001.nii through con_0016.nii and SPM's mask.nii.
Outputs feed the ANOVA, ROI RSA, DISTATIS and searchlight entries.
"""

import argparse
from pathlib import Path
import numpy as np
from bold_analysis_common import image_data, save_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--animal', action='append', nargs='+', required=True,
                        metavar='ID_OR_MODEL_DIR', help='ID followed by qualified session model directories; repeat for each animal')
    parser.add_argument('--brain-mask', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    reference, brain = image_data(args.brain_mask)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    common = brain > 0
    for entry in args.animal:
        animal, *folders = entry
        if not folders:
            parser.error('--animal requires an ID and at least one session model directory')
        total = np.zeros((*reference.shape[:3], 8), dtype=np.float64)
        valid = brain > 0
        minimum = np.full(brain.shape, np.inf)
        maximum = np.full(brain.shape, -np.inf)
        session_names = set()
        for folder in folders:
            folder = Path(folder)
            session_name = folder.parent.parent.name if folder.parent.name == 'Functions' else folder.name
            if session_name in session_names:
                raise ValueError(f'Duplicate session name for {animal}: {session_name}')
            session_names.add(session_name)
            _, model_mask = image_data(folder / 'mask.nii', reference)
            session = np.empty_like(total)
            for condition, first in enumerate((1, 2, 3, 4, 9, 10, 11, 12)):
                _, a = image_data(folder / f'con_{first:04d}.nii', reference)
                _, b = image_data(folder / f'con_{first+4:04d}.nii', reference)
                session[..., condition] = (a + b) / 2
            session_valid = (model_mask > 0) & (brain > 0) & np.isfinite(session).all(axis=3)
            valid &= session_valid
            minimum = np.minimum(minimum, session.min(axis=3))
            maximum = np.maximum(maximum, session.max(axis=3))
            total += np.where(session_valid[..., None], session, 0)
            save_image(np.where(session_valid[..., None], session, np.nan), reference,
                       args.output_dir / 'sessions' / animal / f'{session_name}_conditions.nii.gz')
        means = total / len(folders)
        means[~valid] = np.nan
        save_image(means, reference, args.output_dir / f'{animal}_conditions.nii.gz')
        save_image(valid & (maximum > minimum), reference, args.output_dir / f'{animal}_valid.nii.gz')
        common &= valid
        print(f'{animal}: pooled callers in {len(folders)} session models')
    save_image(common, reference, args.output_dir / 'common_brain_mask.nii.gz')


if __name__ == '__main__':
    main()
