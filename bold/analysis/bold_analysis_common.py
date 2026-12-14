"""Shared numerical and image helpers for the BOLD analyses."""

from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.linalg import helmert

CONDITIONS = ('P-I', 'T-I', 'W-I', 'K-I', 'P-S', 'T-S', 'W-S', 'K-S')
CALLS = ('Phee', 'Trill', 'Twitter', 'Tsikek')
ROI_IDS = tuple(range(34, 58))


def region(roi):
    return 'AU' if roi < 40 else 'LS' if roi < 47 else 'LIT'


def image_data(path, reference=None):
    image = nib.load(str(path))
    if reference is not None:
        if image.shape[:3] != reference.shape[:3] or not np.allclose(image.affine, reference.affine):
            raise ValueError(f'Image grid differs from the reference: {path}')
    return image, image.get_fdata()


def save_image(values, reference, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(np.asarray(values, dtype=np.float32), reference.affine, header), str(path))


def animal_inputs(prepared_dir):
    paths = sorted(Path(prepared_dir).glob('*_conditions.nii.gz'))
    if not paths:
        raise ValueError('No prepared animal condition images found')
    return [(p.name.removesuffix('_conditions.nii.gz'), p) for p in paths]


def effect_weights():
    modification = np.array([1., -1.]) / np.sqrt(2)
    call = helmert(4, full=False)
    return {
        'modification': np.kron(modification, np.ones(4) / 2)[None],
        'call_type': np.kron((np.ones(2) / np.sqrt(2))[None], call),
        'call_modification_interaction': np.kron(modification[None], call),
    }


def effect_f(values, weights):
    """Subjects x eight cells x features; subject-by-effect error term."""
    n = len(values)
    if n < 2:
        raise ValueError('Repeated-measures inference requires at least two subjects/sessions')
    projected = np.einsum('kc,scv->skv', weights, np.asarray(values).reshape(n, 8, -1))
    mean = projected.mean(axis=0)
    df1, df2 = len(weights), (n - 1) * len(weights)
    effect_ss = n * np.sum(mean * mean, axis=0)
    error_ss = np.sum((projected - mean[None]) ** 2, axis=(0, 1))
    with np.errstate(divide='ignore', invalid='ignore'):
        f = (effect_ss / df1) / (error_ss / df2)
    return f, df1, df2
