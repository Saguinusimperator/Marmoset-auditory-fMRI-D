"""Draw the eight-condition CBV depth-profile representation figure."""

import argparse
from pathlib import Path
from itertools import permutations

import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import rankdata, ttest_1samp

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session-profiles', required=True, type=Path,
                        help='Session-level raw-beta profile TSV.')
    parser.add_argument('--animal-profiles', required=True, type=Path,
                        help='Animal-level hemisphere profile TSV.')
    parser.add_argument('--output-dir', required=True, type=Path)
    return parser.parse_args()


STEM = 'depth_profile_representation'
GROUP_STEM = 'depth_profile_representation_animal_profile_group'
COMPOSITE_STEM = 'depth_profile_representation'
SESSION_COMPOSITE_STEM = 'depth_profile_representation_session_level'
INFLUENCE_STEM = 'depth_wise_model_preference_influence_animal_profile_group'
ABLATION_STEM = 'depth_band_ablation_model_correspondence_animal_profile_group'
ROIS = ['AU-C', 'AU-R', 'AU-L', 'LS-C', 'LS-R', 'LIT']
ANIMALS = ['f5', 'm2', 'm3', 'm4']
CALLS = ['Phee', 'Trill', 'Twitter', 'Tsikek']
CONDITIONS = ['P-I', 'T-I', 'W-I', 'K-I', 'P-S', 'T-S', 'W-S', 'K-S']
COLORS = ['#4C78A8', '#E5A33D', '#D46665', '#7864A5']
UPPER = np.triu_indices(8, 1)
CALL_MODEL = np.array([int(i % 4 != j % 4) for i, j in zip(*UPPER)])
MOD_MODEL = np.array([int(i // 4 != j // 4) for i, j in zip(*UPPER)])
BANDS = [('Superficial', 1, 6), ('Middle', 7, 13), ('Deep', 14, 20)]
N_PERMUTATIONS = 200_000
CALL_COLOR = '#4C78A8'
MOD_COLOR = '#D46665'
NONSIGNIFICANT_COLOR = '#8B8B8B'


def rdm_from_curves(curves):
    centered = curves - curves.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    assert np.all(norms > 1e-8)
    unit = centered / norms
    result = 1 - unit @ unit.T
    np.fill_diagonal(result, 0)
    return result, unit, float(norms.min())


def model_score(brain, model):
    return float(np.corrcoef(rankdata(brain), rankdata(model))[0, 1])


def standardized_ranks(values):
    ranks = rankdata(values, method='average')
    centered = ranks - ranks.mean()
    return centered / np.linalg.norm(centered)


def permutation_statistics(animal_rdms, animal_scores):
    indices = np.arange(8)
    models = (indices[:, None] % 4 != indices[None, :] % 4,
              indices[:, None] // 4 != indices[None, :] // 4)
    pattern_maps = ({}, {})
    patterns = ([], [])
    assignment_ids = np.empty((40_320, 2), dtype=np.int16)
    for row, assignment in enumerate(permutations(range(8))):
        for model_index, model in enumerate(models):
            pattern = model[np.ix_(assignment, assignment)][UPPER].astype(np.uint8)
            key = pattern.tobytes()
            if key not in pattern_maps[model_index]:
                pattern_maps[model_index][key] = len(patterns[model_index])
                patterns[model_index].append(standardized_ranks(pattern))
            assignment_ids[row, model_index] = pattern_maps[model_index][key]
    assert row + 1 == 40_320
    neural = np.stack([[standardized_ranks(animal_rdms[(animal, roi)][UPPER])
                        for roi in ROIS] for animal in ANIMALS])
    possible_scores = [np.einsum('arc,pc->arp', neural, np.stack(model_patterns))
                       for model_patterns in patterns]
    for model_index, column in enumerate(('rho_call', 'rho_modification')):
        observed_scores = animal_scores.pivot(index='animal', columns='roi', values=column).reindex(
            index=ANIMALS, columns=ROIS).to_numpy(float)
        assert np.allclose(possible_scores[model_index][:, :, assignment_ids[0, model_index]],
                           observed_scores, atol=1e-12)
    rng = np.random.default_rng(20261112)
    draws = rng.integers(0, len(assignment_ids), size=(len(ANIMALS), N_PERMUTATIONS))
    rows = []
    for roi_index, roi in enumerate(ROIS):
        for model_index, (model, column) in enumerate(
            (('call-type', 'rho_call'), ('modification', 'rho_modification'))
        ):
            observed = float(animal_scores.loc[animal_scores.roi.eq(roi), column].mean())
            null = np.zeros(N_PERMUTATIONS)
            for animal_index in range(len(ANIMALS)):
                ids = assignment_ids[draws[animal_index], model_index]
                null += possible_scores[model_index][animal_index, roi_index, ids] / len(ANIMALS)
            p = (1 + np.count_nonzero(np.abs(null) >= abs(observed) - 1e-12)) / (N_PERMUTATIONS + 1)
            rows.append(dict(test_id=f'{roi}_{model}', roi=roi, model=model,
                             mean_rho=observed, p_two_sided=p,
                             n_animals=len(ANIMALS), n_permutations=N_PERMUTATIONS))
    result = pd.DataFrame(rows)
    order = np.argsort(result.p_two_sided.to_numpy())
    q_sorted = np.minimum.accumulate(
        (result.p_two_sided.to_numpy()[order] * len(result) / np.arange(1, len(result) + 1))[::-1]
    )[::-1]
    q = np.empty(len(result))
    q[order] = np.minimum(1, q_sorted)
    result['q_bh_12_tests'] = q
    result['color_by_uncorrected_p_lt_0p05'] = result.p_two_sided.lt(.05)
    return result


def main(session_profiles, animal_profiles, output_dir):
    INPUT = Path(session_profiles)
    GROUP_INPUT = Path(animal_profiles)
    ROOT = Path(output_dir)
    for part in ['source_data', 'statistics', 'figures', 'qc']:
        (ROOT / part).mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT, sep='\t')
    assert set(data.subj) == set(ANIMALS) and set(data.ROI_Display) == set(ROIS)
    assert data.groupby(['subj', 'session', 'hemisphere']).size().eq(len(ROIS) * len(CONDITIONS) * 20).all()
    key = ['subj', 'session', 'ROI_Display', 'con_idx', 'display_layer']
    assert data.groupby(key).size().eq(2).all()
    sessions = data.groupby(key, as_index=False).raw_beta.mean()
    animals = sessions.groupby(['subj', 'ROI_Display', 'con_idx', 'display_layer'], as_index=False).raw_beta.mean()
    counts = sessions.groupby('subj').session.nunique().reindex(ANIMALS)
    animals['n_sessions'] = animals.subj.map(counts)
    animals['condition'] = animals.con_idx.map(dict(enumerate(CONDITIONS, 1)))
    animals = animals.rename(columns={'subj': 'animal', 'ROI_Display': 'roi'})
    animals.to_csv(ROOT / 'source_data' / f'{STEM}_condition_profiles.tsv', sep='\t', index=False)
    hemisphere_profiles = data.groupby(
        ['subj', 'hemisphere', 'ROI_Display', 'con_idx', 'display_layer'],
        as_index=False).raw_beta.mean()
    session_scales = hemisphere_profiles.groupby('subj').raw_beta.apply(
        lambda values: np.quantile(np.abs(values), .95)).reindex(ANIMALS)
    assert np.isfinite(session_scales).all() and session_scales.gt(0).all()
    normalized_profiles = animals.copy()
    normalized_profiles['normalized_beta'] = (
        normalized_profiles.raw_beta / normalized_profiles.animal.map(session_scales))
    normalized_profiles.to_csv(
        ROOT / 'source_data' / f'{COMPOSITE_STEM}_normalized_condition_profiles.tsv',
        sep='\t', index=False)
    profile_group = normalized_profiles.groupby(
        ['roi', 'con_idx', 'display_layer'], as_index=False).agg(
            mean_beta=('normalized_beta', 'mean'),
            sd_beta=('normalized_beta', 'std'))
    profile_group['sem_beta'] = profile_group.sd_beta / np.sqrt(len(ANIMALS))
    profile_group.to_csv(
        ROOT / 'source_data' / f'{COMPOSITE_STEM}_normalized_condition_profile_group_mean.tsv',
        sep='\t', index=False)
    session_scales.rename('scale_p95').to_csv(
        ROOT / 'qc' / f'{COMPOSITE_STEM}_session_normalization_scales.tsv',
        sep='\t', header=True)

    session_rdms, animal_rdms, group_rdms = {}, {}, {}
    session_bands, animal_bands, group_bands = {}, {}, {}
    norm_rows = []
    for animal in ANIMALS:
        for roi in ROIS:
            session_ids = sorted(sessions.loc[sessions.subj.eq(animal), 'session'].unique())
            for session in session_ids:
                part = sessions[sessions.subj.eq(animal) & sessions.session.eq(session)
                                & sessions.ROI_Display.eq(roi)]
                matrix = part.pivot(index='con_idx', columns='display_layer', values='raw_beta').reindex(
                    index=range(1, 9), columns=range(1, 21)).to_numpy(float)
                assert np.isfinite(matrix).all()
                rdm, unit, min_norm = rdm_from_curves(matrix)
                delta_squared = .5 * (unit[:, None, :] - unit[None, :, :]) ** 2
                bands = {name: delta_squared[:, :, start-1:end].sum(axis=2)
                         for name, start, end in BANDS}
                assert np.allclose(sum(bands.values()), rdm, atol=1e-12)
                session_rdms[(animal, session, roi)] = rdm
                session_bands[(animal, session, roi)] = bands
                norm_rows.append((animal, session, roi, min_norm))
            animal_rdms[(animal, roi)] = np.mean(
                [session_rdms[(animal, s, roi)] for s in session_ids], axis=0)
            animal_bands[(animal, roi)] = {
                name: np.mean([session_bands[(animal, s, roi)][name] for s in session_ids], axis=0)
                for name, _, _ in BANDS}
    for roi in ROIS:
        group_rdms[roi] = np.mean([animal_rdms[(a, roi)] for a in ANIMALS], axis=0)
        group_bands[roi] = {
            name: np.mean([animal_bands[(a, roi)][name] for a in ANIMALS], axis=0)
            for name, _, _ in BANDS}
        assert np.allclose(sum(group_bands[roi].values()), group_rdms[roi], atol=1e-12)

    def rdm_table(items, labels):
        rows = []
        for identity, matrix in items.items():
            for i, row_condition in enumerate(CONDITIONS):
                for j, column_condition in enumerate(CONDITIONS):
                    rows.append((*identity, row_condition, column_condition, matrix[i, j]))
        return pd.DataFrame(rows, columns=labels + ['row_condition', 'column_condition', 'dissimilarity'])

    rdm_table(session_rdms, ['animal', 'session', 'roi']).to_csv(
        ROOT / 'source_data' / f'{STEM}_session_rdms.tsv', sep='\t', index=False)
    rdm_table(animal_rdms, ['animal', 'roi']).to_csv(
        ROOT / 'source_data' / f'{STEM}_animal_rdms.tsv', sep='\t', index=False)
    rdm_table({(roi,): group_rdms[roi] for roi in ROIS}, ['roi']).to_csv(
        ROOT / 'source_data' / f'{STEM}_group_rdms.tsv', sep='\t', index=False)
    band_rows, share_rows = [], []
    for roi in ROIS:
        for name, _, _ in BANDS:
            matrix = group_bands[roi][name]
            share = matrix[UPPER].sum() / group_rdms[roi][UPPER].sum()
            share_rows.append((roi, name, share))
            for i, row_condition in enumerate(CONDITIONS):
                for j, column_condition in enumerate(CONDITIONS):
                    band_rows.append((roi, name, row_condition, column_condition, matrix[i, j]))
    pd.DataFrame(band_rows, columns=['roi', 'band', 'row_condition', 'column_condition',
                                     'distance_contribution']).to_csv(
        ROOT / 'source_data' / f'{STEM}_group_band_contributions.tsv', sep='\t', index=False)
    pd.DataFrame(share_rows, columns=['roi', 'band', 'distance_share']).to_csv(
        ROOT / 'statistics' / f'{STEM}_band_distance_shares.tsv', sep='\t', index=False)
    pd.DataFrame(norm_rows, columns=['animal', 'session', 'roi', 'minimum_centered_curve_norm']).to_csv(
        ROOT / 'qc' / f'{STEM}_curve_norms.tsv', sep='\t', index=False)

    score_rows = []
    session_score_rows = []
    for (animal, session, roi), rdm in session_rdms.items():
        vector = rdm[UPPER]
        session_score_rows.append((animal, session, roi,
                                   model_score(vector, CALL_MODEL),
                                   model_score(vector, MOD_MODEL)))
    session_scores = pd.DataFrame(
        session_score_rows,
        columns=['animal', 'session', 'roi', 'rho_call', 'rho_modification'])
    assert len(session_scores) == counts.sum() * len(ROIS)
    session_scores.to_csv(
        ROOT / 'source_data' / f'{SESSION_COMPOSITE_STEM}_session_model_scores.tsv',
        sep='\t', index=False)
    session_animal_scores = session_scores.groupby(['animal', 'roi'], as_index=False)[
        ['rho_call', 'rho_modification']].mean()
    session_animal_scores.to_csv(
        ROOT / 'statistics' / f'{SESSION_COMPOSITE_STEM}_animal_model_scores.tsv',
        sep='\t', index=False)
    t_rows = []
    for animal in ANIMALS:
        for roi in ROIS:
            block = session_scores.loc[
                session_scores.animal.eq(animal) & session_scores.roi.eq(roi)]
            for model, column in [('call-type', 'rho_call'),
                                  ('modification', 'rho_modification')]:
                values = block[column].to_numpy(float)
                result = ttest_1samp(values, popmean=0, alternative='two-sided')
                t_rows.append((animal, roi, model, len(values), values.mean(),
                               values.std(ddof=1), result.statistic, result.pvalue))
    session_t_tests = pd.DataFrame(
        t_rows, columns=['animal', 'roi', 'model', 'n_sessions', 'mean_rho',
                         'sd_rho', 't_statistic', 'p_two_sided'])
    assert len(session_t_tests) == 4 * 6 * 2
    assert np.isfinite(session_t_tests[['mean_rho', 'sd_rho', 't_statistic',
                                        'p_two_sided']]).all().all()
    session_t_tests.to_csv(
        ROOT / 'statistics' / f'{SESSION_COMPOSITE_STEM}_animal_session_t_tests.tsv',
        sep='\t', index=False)
    session_consensus = session_t_tests.groupby(['roi', 'model'], as_index=False).agg(
        n_animals_significant=('p_two_sided', lambda values: int((values < .05).sum())))
    session_consensus['color_point'] = session_consensus.n_animals_significant.ge(3)
    session_consensus.to_csv(
        ROOT / 'statistics' / f'{SESSION_COMPOSITE_STEM}_three_of_four_color_rule.tsv',
        sep='\t', index=False)
    for animal in ANIMALS:
        for roi in ROIS:
            vector = animal_rdms[(animal, roi)][UPPER]
            score_rows.append((animal, roi, model_score(vector, CALL_MODEL),
                               model_score(vector, MOD_MODEL)))
    scores = pd.DataFrame(score_rows, columns=['animal', 'roi', 'rho_call', 'rho_modification'])
    scores.to_csv(ROOT / 'statistics' / f'{STEM}_animal_model_scores.tsv', sep='\t', index=False)
    band_score_rows = []
    for animal in ANIMALS:
        for roi in ROIS:
            for name, _, _ in BANDS:
                vector = animal_bands[(animal, roi)][name][UPPER]
                band_score_rows.append((animal, roi, name, model_score(vector, CALL_MODEL),
                                        model_score(vector, MOD_MODEL)))
    band_scores = pd.DataFrame(band_score_rows,
                               columns=['animal', 'roi', 'band', 'rho_call', 'rho_modification'])
    band_scores.to_csv(ROOT / 'statistics' / f'{STEM}_animal_band_model_scores.tsv',
                       sep='\t', index=False)
    stats = permutation_statistics(animal_rdms, scores)
    stats_path = ROOT / 'statistics' / f'{STEM}_condition_label_permutation.tsv'
    stats.to_csv(stats_path, sep='\t', index=False)

    legacy = pd.read_csv(GROUP_INPUT, sep='\t')
    assert len(legacy) == 7_680
    assert legacy.groupby(['subj', 'ROI_Display', 'con_idx', 'layer_idx']).size().eq(2).all()
    legacy['display_layer'] = 21 - legacy.layer_idx
    legacy_curves = legacy.groupby(['subj', 'ROI_Display', 'con_idx', 'display_layer'],
                                    as_index=False).mean_value.mean()
    legacy_rdms, legacy_bands = {}, {}
    influence_rows = []
    for animal in ANIMALS:
        for roi in ROIS:
            part = legacy_curves[legacy_curves.subj.eq(animal) & legacy_curves.ROI_Display.eq(roi)]
            matrix = part.pivot(index='con_idx', columns='display_layer', values='mean_value').reindex(
                index=range(1, 9), columns=range(1, 21)).to_numpy(float)
            assert np.isfinite(matrix).all()
            rdm, unit, _ = rdm_from_curves(matrix)
            contribution = .5 * (unit[:, None, :] - unit[None, :, :]) ** 2
            legacy_rdms[(animal, roi)] = rdm
            legacy_bands[(animal, roi)] = {
                name: contribution[:, :, start-1:end].sum(axis=2)
                for name, start, end in BANDS}
            assert np.allclose(sum(legacy_bands[(animal, roi)].values()), rdm, atol=1e-12)
            full_call = model_score(rdm[UPPER], CALL_MODEL)
            full_modification = model_score(rdm[UPPER], MOD_MODEL)
            full_difference = full_call - full_modification
            for depth in range(1, 21):
                reduced, _, _ = rdm_from_curves(np.delete(matrix, depth - 1, axis=1))
                reduced_call = model_score(reduced[UPPER], CALL_MODEL)
                reduced_modification = model_score(reduced[UPPER], MOD_MODEL)
                reduced_difference = reduced_call - reduced_modification
                influence_rows.append((animal, roi, depth, full_call, full_modification,
                                       full_difference, reduced_call, reduced_modification,
                                       reduced_difference, full_difference - reduced_difference))
    influence = pd.DataFrame(influence_rows,
                             columns=['animal', 'roi', 'display_layer', 'rho_call_full',
                                      'rho_modification_full', 'delta_rho_full',
                                      'rho_call_without_layer', 'rho_modification_without_layer',
                                      'delta_rho_without_layer', 'influence'])
    assert len(influence) == 4 * 6 * 20 and np.isfinite(influence.select_dtypes('number')).all().all()
    influence.to_csv(ROOT / 'source_data' / f'{INFLUENCE_STEM}_animal_values.tsv',
                     sep='\t', index=False)
    influence_group = influence.groupby(['roi', 'display_layer'], as_index=False).agg(
        mean_influence=('influence', 'mean'), sd_influence=('influence', 'std'))
    influence_group['sem_influence'] = influence_group.sd_influence / np.sqrt(len(ANIMALS))
    influence_group.to_csv(ROOT / 'source_data' / f'{INFLUENCE_STEM}_group_mean.tsv',
                           sep='\t', index=False)
    legacy_group_rdms = {roi: np.mean([legacy_rdms[(a, roi)] for a in ANIMALS], axis=0)
                         for roi in ROIS}
    legacy_scores = pd.DataFrame([
        (a, roi, model_score(legacy_rdms[(a, roi)][UPPER], CALL_MODEL),
         model_score(legacy_rdms[(a, roi)][UPPER], MOD_MODEL))
        for a in ANIMALS for roi in ROIS],
        columns=['animal', 'roi', 'rho_call', 'rho_modification'])
    legacy_stats = permutation_statistics(legacy_rdms, legacy_scores)
    legacy_stats.to_csv(
        ROOT / 'statistics' / f'{GROUP_STEM}_condition_label_permutation.tsv',
        sep='\t', index=False)
    legacy_band_scores = pd.DataFrame([
        (a, roi, name, model_score(legacy_bands[(a, roi)][name][UPPER], CALL_MODEL),
         model_score(legacy_bands[(a, roi)][name][UPPER], MOD_MODEL))
        for a in ANIMALS for roi in ROIS for name, _, _ in BANDS],
        columns=['animal', 'roi', 'band', 'rho_call', 'rho_modification'])
    ablation_rows = []
    for animal in ANIMALS:
        for roi in ROIS:
            full = legacy_rdms[(animal, roi)]
            for name, _, _ in BANDS:
                ablated = full - legacy_bands[(animal, roi)][name]
                assert ablated.min() > -1e-12
                for model_name, model in [('call-type', CALL_MODEL),
                                          ('modification', MOD_MODEL)]:
                    rho_full = model_score(full[UPPER], model)
                    rho_without = model_score(ablated[UPPER], model)
                    ablation_rows.append((animal, roi, name, model_name, rho_full,
                                          rho_without, rho_full - rho_without))
    ablation_scores = pd.DataFrame(ablation_rows,
                                   columns=['animal', 'roi', 'band', 'model', 'rho_full',
                                            'rho_without_band', 'delta_rho'])
    assert len(ablation_scores) == 4 * 6 * 3 * 2
    assert np.isfinite(ablation_scores[['rho_full', 'rho_without_band', 'delta_rho']]).all().all()
    ablation_scores.to_csv(ROOT / 'statistics' / f'{ABLATION_STEM}_animal_scores.tsv',
                           sep='\t', index=False)
    ablation_group = ablation_scores.groupby(['roi', 'band', 'model'], as_index=False).agg(
        mean_delta_rho=('delta_rho', 'mean'), sd_delta_rho=('delta_rho', 'std'),
        mean_rho_full=('rho_full', 'mean'), mean_rho_without_band=('rho_without_band', 'mean'))
    ablation_group['sem_delta_rho'] = ablation_group.sd_delta_rho / np.sqrt(len(ANIMALS))
    ablation_group.to_csv(ROOT / 'statistics' / f'{ABLATION_STEM}_group_mean.tsv',
                          sep='\t', index=False)
    rdm_table(legacy_rdms, ['animal', 'roi']).to_csv(
        ROOT / 'source_data' / f'{GROUP_STEM}_animal_rdms.tsv', sep='\t', index=False)
    rdm_table({(roi,): legacy_group_rdms[roi] for roi in ROIS}, ['roi']).to_csv(
        ROOT / 'source_data' / f'{GROUP_STEM}_group_rdms.tsv', sep='\t', index=False)
    legacy_band_rows = []
    for roi in ROIS:
        for name, _, _ in BANDS:
            matrix = np.mean([legacy_bands[(a, roi)][name] for a in ANIMALS], axis=0)
            for i, row_condition in enumerate(CONDITIONS):
                for j, column_condition in enumerate(CONDITIONS):
                    legacy_band_rows.append((roi, name, row_condition, column_condition, matrix[i, j]))
    pd.DataFrame(legacy_band_rows,
                 columns=['roi', 'band', 'row_condition', 'column_condition',
                          'distance_contribution']).to_csv(
        ROOT / 'source_data' / f'{GROUP_STEM}_group_band_contributions.tsv',
        sep='\t', index=False)
    legacy_scores.to_csv(ROOT / 'statistics' / f'{GROUP_STEM}_animal_model_scores.tsv',
                         sep='\t', index=False)
    legacy_band_scores.to_csv(ROOT / 'statistics' / f'{GROUP_STEM}_animal_band_model_scores.tsv',
                              sep='\t', index=False)

    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 7, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'axes.spines.right': False, 'axes.spines.top': False})
    all_scores = pd.concat([scores[['rho_call', 'rho_modification']],
                            band_scores[['rho_call', 'rho_modification']],
                            legacy_scores[['rho_call', 'rho_modification']],
                            legacy_band_scores[['rho_call', 'rho_modification']]])
    lower = np.floor((all_scores.min().min() - .05) * 10) / 10
    upper = np.ceil((all_scores.max().max() + .05) * 10) / 10
    vmax = max(matrix.max() for matrices in (group_rdms, legacy_group_rdms)
               for matrix in matrices.values())
    vmax = np.ceil(vmax * 10) / 10
    assert lower < 0 < upper

    def draw_figure(rdms, full_scores, depth_scores, output_stem, source_label):
        fig = plt.figure(figsize=(240/25.4, 170/25.4))
        outer = fig.add_gridspec(2, 1, left=.09, right=.95, top=.89, bottom=.13,
                                 height_ratios=[1.45, 1], hspace=.55)
        grid_a = outer[0].subgridspec(2, 3, wspace=.38, hspace=.57)
        rdm_axes = []
        for k, roi in enumerate(ROIS):
            ax = fig.add_subplot(grid_a[k//3, k%3])
            image = ax.imshow(rdms[roi], cmap='viridis', vmin=0, vmax=vmax)
            ax.set_title(roi, fontsize=8)
            ax.axvline(3.5, color='white', lw=.5)
            ax.axhline(3.5, color='white', lw=.5)
            ax.set_xticks(range(8), CONDITIONS if k >= 3 else [], rotation=90, fontsize=5)
            ax.set_yticks(range(8), CONDITIONS if k%3 == 0 else [], fontsize=5)
            rdm_axes.append(ax)
        fig.colorbar(image, ax=rdm_axes, label='1 − Pearson r', shrink=.75, pad=.012)

        def correspondence(ax, values, title=None):
            means = values.groupby('roi')[['rho_call', 'rho_modification']].mean().reindex(ROIS)
            assert means.notna().all().all()
            y = np.arange(len(ROIS))
            for start, end, shade in [(0, 2, '#DCE9F4'), (3, 4, '#F3E7D7'), (5, 5, '#E9E2F1')]:
                ax.axhspan(start-.5, end+.5, color=shade, alpha=.55, zorder=0)
            ax.hlines(y, means.rho_call, means.rho_modification,
                      color='#AAAAAA', linewidth=.8, zorder=1)
            ax.scatter(means.rho_call, y, s=18, marker='o', color=CALL_COLOR, zorder=3)
            ax.scatter(means.rho_modification, y, s=18, marker='s', color=MOD_COLOR, zorder=3)
            ax.axvline(0, color='#777777', lw=.6, zorder=1)
            ax.set_xlim(lower, upper)
            ax.set_ylim(len(ROIS)-.5, -.5)
            ax.set_yticks(y, ROIS, fontsize=5.5)
            ax.tick_params(axis='y', length=0, pad=2)
            ax.tick_params(axis='x', labelsize=5)
            ax.set_xlabel('Spearman ρ', fontsize=6)
            ax.grid(axis='x', color='#DDDDDD', lw=.4)
            if title: ax.set_title(title, fontsize=7, pad=5)

        bottom = outer[1].subgridspec(1, 4, wspace=.42)
        correspondence(fig.add_subplot(bottom[0, 0]), full_scores, 'Full depth')
        for j, (name, _, _) in enumerate(BANDS):
            correspondence(fig.add_subplot(bottom[0, j+1]),
                           depth_scores[depth_scores.band.eq(name)], name)
        panel_y = outer[1].get_position(fig).y1 + .055
        fig.text(.025, .955, 'A', fontsize=10, fontweight='bold', va='bottom')
        fig.text(.09, .955, f'{source_label} depth-profile RDMs', fontsize=8,
                 fontweight='bold', va='bottom')
        fig.text(.025, panel_y, 'B', fontsize=10, fontweight='bold', va='bottom')
        fig.text(.09, panel_y, 'Model correspondence', fontsize=8, fontweight='bold', va='bottom')
        fig.text(.32, panel_y, 'C', fontsize=10, fontweight='bold', va='bottom')
        fig.text(.36, panel_y, 'Model correspondence by cortical depth',
                 fontsize=8, fontweight='bold', va='bottom')
        handles = [Line2D([], [], linestyle='none', marker='o', markersize=4,
                          color=CALL_COLOR, label='Call type'),
                   Line2D([], [], linestyle='none', marker='s', markersize=4,
                          color=MOD_COLOR, label='Modification')]
        fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.96, .965),
                   ncol=2, frameon=False, fontsize=6)
        for ext in ['svg', 'pdf', 'png', 'tiff']:
            fig.savefig(ROOT / 'figures' / f'{output_stem}.{ext}',
                        dpi=600 if ext in ['png', 'tiff'] else None)
        plt.close(fig)

    draw_figure(legacy_group_rdms, legacy_scores, legacy_band_scores,
                GROUP_STEM, 'Animal-mean')

    # Figure 6: session-profile amplitudes above original group-data geometry.
    fig6 = plt.figure(figsize=(240/25.4, 180/25.4))
    layout = fig6.add_gridspec(2, 1, left=.085, right=.965, top=.86,
                               bottom=.10, height_ratios=[1.2, 1], hspace=.66)
    profile_grid = layout[0].subgridspec(2, 3, wspace=.36, hspace=.56)
    profile_axes = []
    for k, roi in enumerate(ROIS):
        ax = fig6.add_subplot(profile_grid[k//3, k%3])
        for con_idx in range(1, 9):
            block = profile_group.loc[
                profile_group.roi.eq(roi) & profile_group.con_idx.eq(con_idx)
            ].sort_values('display_layer')
            assert len(block) == 20
            depth = block.display_layer.to_numpy(float)
            mean = block.mean_beta.to_numpy(float)
            sem = block.sem_beta.to_numpy(float)
            color = COLORS[(con_idx-1) % 4]
            style = '-' if con_idx <= 4 else '--'
            ax.fill_between(depth, mean-sem, mean+sem, color=color, alpha=.12,
                            linewidth=0)
            ax.plot(depth, mean, color=color, lw=1.0, ls=style)
        ax.set_title(roi, fontsize=7, pad=3)
        ax.set_xlim(1, 20)
        ax.set_xticks([1, 10, 20])
        ax.tick_params(axis='both', labelsize=5.5, length=2)
        if k >= 3:
            ax.set_xlabel('Depth (superficial → deep)', fontsize=5.5)
        if k % 3 == 0:
            ax.set_ylabel('Normalized CBV β (a.u.)', fontsize=5.5)
        profile_axes.append(ax)

    lower_grid = layout[1].subgridspec(1, 2, width_ratios=[2, 1], wspace=.18)
    rdm_grid = lower_grid[0].subgridspec(2, 4,
        width_ratios=[1, 1, 1, .10], wspace=.24, hspace=.50)
    rdm_axes = []
    for k, roi in enumerate(ROIS):
        ax = fig6.add_subplot(rdm_grid[k//3, k%3])
        rdm_image = ax.imshow(legacy_group_rdms[roi], cmap='viridis',
                              vmin=0, vmax=vmax, interpolation='nearest')
        ax.set_title(roi, fontsize=6.5, pad=3)
        ax.axvline(3.5, color='white', lw=.45)
        ax.axhline(3.5, color='white', lw=.45)
        ax.set_xticks(range(8), CONDITIONS if k >= 3 else [],
                      rotation=90, fontsize=4.4)
        ax.set_yticks(range(8), CONDITIONS if k%3 == 0 else [], fontsize=4.4)
        ax.tick_params(length=1, pad=1)
        rdm_axes.append(ax)
    color_axis = fig6.add_subplot(rdm_grid[:, 3])
    colorbar = fig6.colorbar(rdm_image, cax=color_axis)
    colorbar.set_label('1 − Pearson r', fontsize=5)
    colorbar.ax.tick_params(labelsize=4.5)

    model_axis = fig6.add_subplot(lower_grid[1])
    model_means = legacy_scores.groupby('roi')[
        ['rho_call', 'rho_modification']].mean().reindex(ROIS)
    call_stats = legacy_stats.set_index(['roi', 'model']).loc[
        [(roi, 'call-type') for roi in ROIS]]
    modification_stats = legacy_stats.set_index(['roi', 'model']).loc[
        [(roi, 'modification') for roi in ROIS]]
    assert np.allclose(call_stats.mean_rho, model_means.rho_call)
    assert np.allclose(modification_stats.mean_rho, model_means.rho_modification)
    y = np.arange(len(ROIS))
    for start, end, shade in [(0, 2, '#DCE9F4'), (3, 4, '#F3E7D7'),
                              (5, 5, '#E9E2F1')]:
        model_axis.axhspan(start-.5, end+.5, color=shade, alpha=.55, zorder=0)
    model_axis.hlines(y, model_means.rho_call, model_means.rho_modification,
                      color='#AAAAAA', lw=.8, zorder=1)
    call_colors = np.where(call_stats.p_two_sided.to_numpy() < .05,
                           CALL_COLOR, NONSIGNIFICANT_COLOR)
    modification_colors = np.where(modification_stats.p_two_sided.to_numpy() < .05,
                                   MOD_COLOR, NONSIGNIFICANT_COLOR)
    model_axis.scatter(model_means.rho_call, y, s=17, marker='o',
                       c=call_colors, zorder=3)
    model_axis.scatter(model_means.rho_modification, y, s=17, marker='s',
                       c=modification_colors, zorder=3)
    model_axis.axvline(0, color='#777777', lw=.6)
    model_axis.set_xlim(lower, upper)
    model_axis.set_ylim(5.5, -.5)
    model_axis.set_yticks(y, ROIS, fontsize=5.5)
    model_axis.tick_params(axis='y', length=0, pad=2)
    model_axis.tick_params(axis='x', labelsize=5)
    model_axis.set_xlabel('Spearman ρ', fontsize=6)
    model_axis.grid(axis='x', color='#DDDDDD', lw=.4)
    model_axis.set_title('Full-depth model correspondence', fontsize=7, pad=5)

    fig6.text(.025, .955, 'A', fontsize=10, fontweight='bold', va='top')
    fig6.text(.085, .955, 'Call- and modification-specific depth profiles',
              fontsize=8, fontweight='bold', va='top')
    fig6.text(.025, .440, 'B', fontsize=10, fontweight='bold', va='top')
    fig6.text(.085, .440, 'Depth-profile representational dissimilarity',
              fontsize=8, fontweight='bold', va='top')
    fig6.text(.685, .440, 'C', fontsize=10, fontweight='bold', va='top')
    fig6.text(.738, .440, 'Model correspondence',
              fontsize=8, fontweight='bold', va='top')
    call_handles = [Line2D([0], [0], color=COLORS[i], lw=1.2) for i in range(4)]
    style_handles = [Line2D([0], [0], color='#4A4A4A', lw=1.2, ls=s)
                     for s in ['-', '--']]
    fig6.legend(call_handles + style_handles,
                CALLS + ['Intact', 'Phase-Scrambled'], loc='upper center',
                bbox_to_anchor=(.55, .92), ncol=6, frameon=False, fontsize=5.5)
    significance_handles = [
        Line2D([], [], linestyle='none', marker='o', markersize=4,
               color=CALL_COLOR, label='Call-type: p < 0.05'),
        Line2D([], [], linestyle='none', marker='s', markersize=4,
               color=MOD_COLOR, label='Modification: p < 0.05'),
        Line2D([], [], linestyle='none', marker='o', markersize=4,
               color=NONSIGNIFICANT_COLOR, label='p ≥ 0.05')]
    fig6.legend(handles=significance_handles, loc='lower right',
                bbox_to_anchor=(.965, .035), ncol=3, frameon=False, fontsize=5)
    for ext in ['svg', 'pdf', 'png', 'tiff']:
        fig6.savefig(ROOT / 'figures' / f'{COMPOSITE_STEM}.{ext}',
                     dpi=600 if ext in ['png', 'tiff'] else None)

    # Preserve the preceding group-data composite; render its session-data companion.
    for ax, roi in zip(rdm_axes, ROIS):
        ax.images[0].set_data(group_rdms[roi])
    model_axis.clear()
    session_means = session_animal_scores.groupby('roi')[
        ['rho_call', 'rho_modification']].mean().reindex(ROIS)
    call_consensus = session_consensus.set_index(['roi', 'model']).loc[
        [(roi, 'call-type') for roi in ROIS]]
    modification_consensus = session_consensus.set_index(['roi', 'model']).loc[
        [(roi, 'modification') for roi in ROIS]]
    assert np.isfinite(session_means.to_numpy()).all()
    assert session_means.min().min() >= lower and session_means.max().max() <= upper
    for start, end, shade in [(0, 2, '#DCE9F4'), (3, 4, '#F3E7D7'),
                              (5, 5, '#E9E2F1')]:
        model_axis.axhspan(start-.5, end+.5, color=shade, alpha=.55, zorder=0)
    model_axis.hlines(y, session_means.rho_call,
                      session_means.rho_modification,
                      color='#AAAAAA', lw=.8, zorder=1)
    call_colors = np.where(call_consensus.color_point.to_numpy(),
                           CALL_COLOR, NONSIGNIFICANT_COLOR)
    modification_colors = np.where(modification_consensus.color_point.to_numpy(),
                                   MOD_COLOR, NONSIGNIFICANT_COLOR)
    model_axis.scatter(session_means.rho_call, y, s=17, marker='o',
                       c=call_colors, zorder=3)
    model_axis.scatter(session_means.rho_modification, y, s=17, marker='s',
                       c=modification_colors, zorder=3)
    model_axis.axvline(0, color='#777777', lw=.6)
    model_axis.set_xlim(lower, upper)
    model_axis.set_ylim(5.5, -.5)
    model_axis.set_yticks(y, ROIS, fontsize=5.5)
    model_axis.tick_params(axis='y', length=0, pad=2)
    model_axis.tick_params(axis='x', labelsize=5)
    model_axis.set_xlabel('Spearman ρ', fontsize=6)
    model_axis.grid(axis='x', color='#DDDDDD', lw=.4)
    model_axis.set_title('Full-depth model correspondence', fontsize=7, pad=5)
    fig6.legends[-1].remove()
    session_legend = [
        Line2D([], [], linestyle='none', marker='o', markersize=4,
               color=CALL_COLOR, label='Call-type: ≥3/4 significant'),
        Line2D([], [], linestyle='none', marker='s', markersize=4,
               color=MOD_COLOR, label='Modification: ≥3/4 significant'),
        Line2D([], [], linestyle='none', marker='o', markersize=4,
               color=NONSIGNIFICANT_COLOR, label='Threshold not met')]
    fig6.legend(handles=session_legend, loc='lower right',
                bbox_to_anchor=(.965, .035), ncol=3, frameon=False, fontsize=5)
    fig6.text(.085, .416, 'Session-level RDMs', fontsize=5.4, color='#555555')
    fig6.text(.738, .416, 'Per-animal session t tests; p < 0.05',
              fontsize=5.4, color='#555555')
    for ext in ['svg', 'pdf', 'png', 'tiff']:
        fig6.savefig(ROOT / 'figures' / f'{SESSION_COMPOSITE_STEM}.{ext}',
                     dpi=600 if ext in ['png', 'tiff'] else None)

    # Restore the original-data panels and correct that composite's wide layout.
    for ax, roi in zip(rdm_axes, ROIS):
        ax.images[0].set_data(legacy_group_rdms[roi])
        ax.set_xticks(range(8), CONDITIONS, rotation=45, ha='right',
                      rotation_mode='anchor', fontsize=5)
        ax.set_yticks([])
        ax.tick_params(axis='x', length=1, pad=1)
        for index, tick_label in enumerate(ax.get_xticklabels()):
            tick_label.set_color('#222222' if index < 4 else '#999999')
    model_axis.clear()
    for start, end, shade in [(0, 2, '#DCE9F4'), (3, 4, '#F3E7D7'),
                              (5, 5, '#E9E2F1')]:
        model_axis.axhspan(start-.5, end+.5, color=shade, alpha=.55, zorder=0)
    model_axis.hlines(y, model_means.rho_call, model_means.rho_modification,
                      color='#AAAAAA', lw=.8, zorder=1)
    model_axis.scatter(model_means.rho_call, y, s=17, marker='o',
                       color=CALL_COLOR, zorder=3)
    model_axis.scatter(model_means.rho_modification, y, s=17, marker='s',
                       color=MOD_COLOR, zorder=3)
    model_axis.axvline(0, color='#777777', lw=.6)
    model_axis.set_xlim(lower, upper)
    model_axis.set_ylim(5.5, -.5)
    model_axis.set_yticks(y, ROIS, fontsize=5.5)
    model_axis.tick_params(axis='y', length=0, pad=2)
    model_axis.tick_params(axis='x', labelsize=5)
    model_axis.set_xlabel('Spearman ρ', fontsize=6)
    model_axis.grid(axis='x', color='#DDDDDD', lw=.4)
    model_axis.set_title('Full-depth model correspondence', fontsize=7, pad=5)
    fig6.legends[-1].remove()
    model_handles = [
        Line2D([], [], linestyle='none', marker='o', markersize=4,
               color=CALL_COLOR, label='Call-type model'),
        Line2D([], [], linestyle='none', marker='s', markersize=4,
               color=MOD_COLOR, label='Modification model')]
    fig6.legend(handles=model_handles, loc='lower right',
                bbox_to_anchor=(.965, .025), ncol=2, frameon=False, fontsize=5.5)
    for label in list(fig6.texts):
        if label.get_text() in ('Session-level RDMs',
                                'Per-animal session t tests; p < 0.05'):
            label.remove()
        elif label.get_text() in ('B', 'C',
                                  'Depth-profile representational dissimilarity',
                                  'Model correspondence'):
            label.set_y(.44)
    fig6.set_size_inches(190/25.4, 190/25.4)
    layout.update(left=.105, right=.965, top=.86, bottom=.08, hspace=.32)
    layout.set_height_ratios([1.02, 1.18])
    for ext in ['svg', 'pdf', 'png', 'tiff']:
        fig6.savefig(ROOT / 'figures' / f'{COMPOSITE_STEM}.{ext}',
                     dpi=600 if ext in ['png', 'tiff'] else None)
    plt.close(fig6)

    influence_matrix = influence_group.pivot(index='roi', columns='display_layer',
                                              values='mean_influence').reindex(
        index=ROIS, columns=range(1, 21)).to_numpy(float)
    assert influence_matrix.shape == (6, 20) and np.isfinite(influence_matrix).all()
    influence_limit = np.ceil(np.abs(influence_matrix).max() * 1000) / 1000
    heatmap = plt.figure(figsize=(180/25.4, 76/25.4))
    ax = heatmap.add_axes([.105, .22, .73, .52])
    image = ax.imshow(influence_matrix, cmap='RdBu', vmin=-influence_limit,
                      vmax=influence_limit, aspect='auto', interpolation='nearest')
    ax.set_xticks(range(20), [f'L{d}' for d in range(1, 21)], rotation=90, fontsize=5.5)
    ax.set_yticks(range(6), ROIS, fontsize=7)
    ax.set_xlabel('Cortical depth (superficial to deep)', fontsize=7)
    ax.tick_params(length=0)
    for boundary in (5.5, 12.5):
        ax.axvline(boundary, color='white', lw=1)
    for boundary in (2.5, 4.5):
        ax.axhline(boundary, color='white', lw=1)
    for label, x in [('Superficial', 2.5), ('Middle', 9), ('Deep', 16)]:
        ax.text(x, -1.0, label, ha='center', va='bottom', fontsize=7)
    bar = heatmap.colorbar(image, cax=heatmap.add_axes([.855, .22, .022, .52]))
    bar.set_label('Influence on Δρ', fontsize=7)
    bar.ax.tick_params(labelsize=6)
    heatmap.text(.105, .94, 'Depth-wise influence on relative model correspondence',
                 fontsize=9, fontweight='bold', va='top')
    heatmap.text(.105, .865, 'Full Δρ − Δρ after excluding each layer  |  Group mean of four animals',
                 fontsize=6.5, color='#555555', va='top')
    heatmap.text(.105, .07, 'Red: modification preference  |  Blue: call-type preference',
                 fontsize=6, color='#555555')
    for ext in ['svg', 'pdf', 'png', 'tiff']:
        heatmap.savefig(ROOT / 'figures' / f'{INFLUENCE_STEM}.{ext}',
                        dpi=600 if ext in ['png', 'tiff'] else None)
    plt.close(heatmap)

    band_limit = np.ceil(ablation_group.mean_delta_rho.abs().max() * 100) / 100
    ablation_fig = plt.figure(figsize=(170/25.4, 97/25.4))
    ablation_grid = ablation_fig.add_gridspec(1, 2, left=.14, right=.94,
                                             top=.78, bottom=.27, wspace=.42)
    for j, (model, title, positive_color) in enumerate([
        ('call-type', 'Call-type model', CALL_COLOR),
        ('modification', 'Modification model', MOD_COLOR),
    ]):
        ax = ablation_fig.add_subplot(ablation_grid[0, j])
        matrix = ablation_group[ablation_group.model.eq(model)].pivot(
            index='roi', columns='band', values='mean_delta_rho').reindex(
                index=ROIS, columns=[name for name, _, _ in BANDS]).to_numpy(float)
        assert matrix.shape == (6, 3) and np.isfinite(matrix).all()
        color_map = mpl.colors.LinearSegmentedColormap.from_list(
            model, ['#59616B', '#FFFFFF', positive_color])
        image = ax.imshow(matrix, cmap=color_map, vmin=-band_limit, vmax=band_limit,
                          interpolation='nearest', aspect='auto')
        ax.set_title(title, fontsize=8, color=positive_color, pad=8)
        ax.set_xticks(range(3), [name for name, _, _ in BANDS], fontsize=6)
        ax.set_yticks(range(6), ROIS, fontsize=6.5)
        ax.tick_params(length=0)
        for boundary in (2.5, 4.5):
            ax.axhline(boundary, color='white', lw=1.2)
        for row in range(6):
            for col in range(3):
                value = matrix[row, col]
                ax.text(col, row, f'{value:+.3f}', ha='center', va='center', fontsize=6,
                        color='white' if abs(value) > .55 * band_limit else '#2D2D2D')
        colorbar = ablation_fig.colorbar(image, ax=ax, orientation='horizontal',
                                        fraction=.06, pad=.14)
        colorbar.set_label('Change in Spearman ρ', fontsize=6)
        colorbar.ax.tick_params(labelsize=5.5)
    ablation_fig.text(.14, .95, 'Depth-band influence on model correspondence',
                      fontsize=9, fontweight='bold', va='top')
    ablation_fig.text(.14, .89, 'Full RDM minus one band contribution; four-animal mean',
                      fontsize=6.5, color='#555555', va='top')
    ablation_fig.text(.14, .06,
                      'Positive: ρ falls after removal  |  Negative: ρ rises after removal',
                      fontsize=6, color='#555555')
    for ext in ['svg', 'pdf', 'png', 'tiff']:
        ablation_fig.savefig(ROOT / 'figures' / f'{ABLATION_STEM}.{ext}',
                             dpi=600 if ext in ['png', 'tiff'] else None)
    plt.close(ablation_fig)

    supplement = plt.figure(figsize=(180/25.4, 115/25.4))
    axes = supplement.subplots(2, 3, sharex=True)
    for k, roi in enumerate(ROIS):
        ax = axes.flat[k]
        matrix = animals[animals.roi.eq(roi)].groupby(['con_idx', 'display_layer']).raw_beta.mean().unstack().reindex(
            index=range(1, 9), columns=range(1, 21)).to_numpy(float)
        for c in range(4):
            ax.plot(range(1, 21), matrix[c], color=COLORS[c], lw=1.1)
            ax.plot(range(1, 21), matrix[c+4], color=COLORS[c], lw=1.1, ls='--')
        ax.set_title(roi, fontsize=8)
        ax.set_xticks([1, 10, 20])
        if k >= 3: ax.set_xlabel('Depth (superficial to deep)')
        if k%3 == 0: ax.set_ylabel('Raw CBV β (a.u.)')
    call_handles = [Line2D([0], [0], color=COLORS[i], lw=1.3) for i in range(4)]
    style_handles = [Line2D([0], [0], color='#4A4A4A', lw=1.3, ls=s) for s in ['-', '--']]
    supplement.legend(call_handles + style_handles, CALLS + ['Intact', 'Phase-Scrambled'],
                      loc='upper center', ncol=6, bbox_to_anchor=(.5, .98), frameon=False)
    supplement.subplots_adjust(left=.12, right=.98, top=.85, bottom=.13, hspace=.5, wspace=.38)
    for ext in ['svg', 'pdf', 'png', 'tiff']:
        supplement.savefig(ROOT / 'figures' / f'{STEM}_condition_depth_profiles.{ext}',
                           dpi=600 if ext in ['png', 'tiff'] else None)
    plt.close(supplement)
    print(f'Rendered session and animal-mean-profile figures: {len(session_rdms)} session RDMs, '
          f'24 animal RDMs per version, {len(stats)} retained full-depth permutation tests')


if __name__ == '__main__':
    args = parse_args()
    main(args.session_profiles, args.animal_profiles, args.output_dir)
