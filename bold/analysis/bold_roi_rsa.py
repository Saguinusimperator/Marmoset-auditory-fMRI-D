"""Animal-level BOLD ROI RDMs, model correspondence and regional Page trend.

Inputs come from prepare_bold_conditions. All 24 MBM subareas (labels 34-57)
are analysed. Model inference uses independent condition-label permutations
within each animal, with 200,000 Monte Carlo draws by default.
"""

import argparse
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, page_trend_test
from bold_analysis_common import animal_inputs, image_data, ROI_IDS, CONDITIONS, region

UPPER = np.triu_indices(8, 1)


def model_vectors():
    i, j = UPPER
    return np.stack((i % 4 != j % 4, i // 4 != j // 4)).astype(float)


def centered_unit(values):
    centered = values - np.mean(values, axis=-1, keepdims=True)
    return centered / np.linalg.norm(centered, axis=-1, keepdims=True)


def permutation_indices():
    assignments = np.array(list(permutations(range(8))))
    indices = np.zeros((8, 8), dtype=int)
    indices[UPPER] = np.arange(28)
    indices[(UPPER[1], UPPER[0])] = np.arange(28)
    return indices[assignments[:, UPPER[0]], assignments[:, UPPER[1]]]


def model_statistics(rdms, indices, draws, rng):
    model_ranks = centered_unit(np.stack([rankdata(m) for m in model_vectors()]))
    ranks = centered_unit(np.stack([rankdata(r[UPPER]) for r in rdms]))
    observed = ranks @ model_ranks.T
    if not np.isfinite(observed).all():
        raise ValueError('Model correlation is undefined for a constant RDM')
    allocation_scores = np.stack([r[indices] @ model_ranks.T for r in ranks])
    chosen = rng.integers(0, len(indices), size=(draws, len(rdms)))
    null = allocation_scores[np.arange(len(rdms))[None], chosen].mean(axis=1)
    p = (np.sum(np.abs(null) >= np.abs(observed.mean(axis=0)) - 1e-15, axis=0) + 1) / (draws + 1)
    return observed, p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-dir', required=True, type=Path)
    parser.add_argument('--atlas', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--permutations', type=int, default=200_000)
    parser.add_argument('--seed', type=int, default=20261212)
    args = parser.parse_args()
    inputs = animal_inputs(args.prepared_dir)
    reference, atlas = image_data(args.atlas)
    rdms = np.empty((len(inputs), len(ROI_IDS), 8, 8))
    cells, scores, counts, tests = [], [], [], []
    for a, (animal, path) in enumerate(inputs):
        _, data = image_data(path, reference)
        _, valid = image_data(args.prepared_dir / f'{animal}_valid.nii.gz', reference)
        for r, roi in enumerate(ROI_IDS):
            selected = (atlas == roi) & (valid > 0)
            patterns = data[selected].T
            usable = np.isfinite(patterns).all(axis=0)
            patterns = patterns[:, usable]
            if patterns.shape[1] < 2:
                raise ValueError(f'{animal}, ROI {roi}: fewer than two usable voxels')
            matrix = 1 - np.corrcoef(patterns)
            np.fill_diagonal(matrix, 0)
            if not np.isfinite(matrix).all():
                raise ValueError(f'{animal}, ROI {roi}: nonfinite correlation distance')
            rdms[a, r] = matrix
            counts.append(dict(animal=animal, roi_id=roi, usable_voxels=patterns.shape[1]))
            for i, j in np.ndindex(8, 8):
                cells.append(dict(animal=animal, roi_id=roi, group=region(roi),
                                  row_condition=CONDITIONS[i], column_condition=CONDITIONS[j],
                                  dissimilarity=matrix[i, j]))
    indices = permutation_indices()
    rng = np.random.default_rng(args.seed)
    for r, roi in enumerate(ROI_IDS):
        observed, p = model_statistics(rdms[:, r], indices, args.permutations, rng)
        for a, (animal, _) in enumerate(inputs):
            scores.append(dict(animal=animal, roi_id=roi, group=region(roi),
                               rho_call=observed[a, 0], rho_modification=observed[a, 1],
                               delta_rho=observed[a, 0] - observed[a, 1]))
        for m, model in enumerate(('call_type', 'modification')):
            values = observed[:, m]
            tests.append(dict(roi_id=roi, model=model, mean_rho=values.mean(),
                              sem_rho=values.std(ddof=1) / np.sqrt(len(values)),
                              p_two_sided_uncorrected=p[m], n_draws=args.permutations,
                              seed=args.seed, n_animals=len(values)))
    score_table = pd.DataFrame(scores)
    regional = score_table.groupby(['animal', 'group'], as_index=False).delta_rho.mean()
    ordered = regional.pivot(index='animal', columns='group', values='delta_rho')[['AU', 'LS', 'LIT']].to_numpy()
    decreasing = page_trend_test(ordered[:, ::-1], method='exact')
    increasing = page_trend_test(ordered, method='exact')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [('animal_roi_rdms', cells), ('animal_roi_model_scores', scores),
                       ('model_correspondence_permutations', tests), ('roi_voxel_counts', counts)]:
        pd.DataFrame(rows).to_csv(args.output_dir / f'{name}.tsv', sep='\t', index=False)
    regional.to_csv(args.output_dir / 'regional_model_advantage.tsv', sep='\t', index=False)
    pd.DataFrame([dict(test_id='au_ls_lit_model_advantage', page_l_decreasing=decreasing.statistic,
                       p_decreasing=decreasing.pvalue, p_increasing=increasing.pvalue,
                       p_two_sided=min(1, 2 * min(decreasing.pvalue, increasing.pvalue)),
                       n_animals=len(inputs))]).to_csv(args.output_dir / 'regional_page_trend.tsv', sep='\t', index=False)
    np.savez_compressed(args.output_dir / 'animal_roi_rdms.npz', rdms=rdms,
                        animals=np.array([a for a, _ in inputs]), roi_ids=ROI_IDS,
                        conditions=CONDITIONS)


if __name__ == '__main__':
    main()
