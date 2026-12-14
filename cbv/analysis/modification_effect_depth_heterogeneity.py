import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description='CBV modification-effect depth heterogeneity.')
    parser.add_argument('--animal-profiles', required=True, type=Path,
                        help='Animal Intact/PhaseScrambled/Delta_Beta profile TSV.')
    parser.add_argument('--session-profiles', type=Path,
                        help='Session raw-beta profile TSV; required for the session supplement.')
    parser.add_argument('--group-statistics', required=True, type=Path,
                        help='AU-versus-other-ROI statistics TSV.')
    parser.add_argument('--group-pairs', required=True, type=Path,
                        help='Animal AU-versus-other-ROI paired-value TSV.')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--main-only', action='store_true')
    args = parser.parse_args()
    if not args.main_only and args.session_profiles is None:
        parser.error('--session-profiles is required unless --main-only is supplied')
    return args


ROIS = ['AU-C', 'AU-R', 'AU-L', 'LS-C', 'LS-R', 'LIT']
CALLS = ['Phee', 'Trill', 'Tsikek', 'Twitter']
ANIMALS = ['f5', 'm2', 'm3', 'm4']
COLORS = ['#4C78A8', '#E5A33D', '#7864A5', '#D46665']
AU_COLORS = ['#0F4D92', '#E28E2C', '#7C6CCF', '#42949E']
BANDS = [('Superficial', 1, 6, '#A9A9A9'),
         ('Middle', 7, 13, '#737373'),
         ('Deep', 14, 20, '#3E3E3E')]
MAIN_STEM = 'call_type_modification_relative_depth_band_contributions_norms'
SUPPLEMENT_STEM = 'individual_relative_depth_band_contributions_norms'
SESSION_SUPPLEMENT_STEM = 'session_level_relative_depth_band_contributions'


def load_animal_profiles(ANIMAL_PATH, ROOT):
    source = pd.read_csv(ANIMAL_PATH, sep='\t')
    animal = source[['subj', 'ROI_Display', 'call_type', 'display_layer',
                     'Delta_Beta']].rename(columns={'Delta_Beta': 'delta_beta'})
    assert len(animal) == 1_920
    assert set(animal.subj) == set(ANIMALS)
    assert set(animal.ROI_Display) == set(ROIS)
    assert set(animal.call_type) == set(CALLS)
    assert set(animal.display_layer) == set(range(1, 21))
    assert np.allclose(source.Delta_Beta, source.Intact - source.PhaseScrambled)
    animal.to_csv(ROOT / 'source_data' / f'{MAIN_STEM}_animal_delta_beta.tsv',
                  sep='\t', index=False)
    idx = pd.MultiIndex.from_product(
        [ANIMALS, ROIS, CALLS, range(1, 21)],
        names=['subj', 'ROI_Display', 'call_type', 'display_layer']
    )
    a = animal.set_index(['subj', 'ROI_Display', 'call_type', 'display_layer']).delta_beta
    a = a.reindex(idx).to_numpy().reshape(4, 6, 4, 20)
    assert np.isfinite(a).all()
    return a


def compute_differentiation(a, ROOT):
    deviations = np.square(a - a.mean(axis=2, keepdims=True)).sum(axis=2)
    denominator = np.square(a).sum(axis=(2, 3))
    assert (denominator > 0).all()
    contribution = deviations / denominator[:, :, None]
    h2 = contribution.sum(axis=2)
    assert np.allclose(h2, deviations.sum(axis=2) / denominator)
    h2_rows = [dict(animal=animal, roi=roi, h2=h2[i, j])
               for i, animal in enumerate(ANIMALS) for j, roi in enumerate(ROIS)]
    contribution_rows = [dict(animal=animal, roi=roi, display_layer=d + 1,
                              contribution=contribution[i, j, d])
                         for i, animal in enumerate(ANIMALS)
                         for j, roi in enumerate(ROIS) for d in range(20)]
    h2_table = pd.DataFrame(h2_rows)
    for stem in [MAIN_STEM, SUPPLEMENT_STEM]:
        h2_table.to_csv(ROOT / 'source_data' / f'{stem}_h2.tsv',
                        sep='\t', index=False)
    pd.DataFrame(contribution_rows).to_csv(
        ROOT / 'source_data' / f'{MAIN_STEM}_depth_contribution.tsv',
        sep='\t', index=False)
    band_contribution = np.stack(
        [contribution[:, :, first - 1:last].sum(axis=2)
         for _, first, last, _ in BANDS], axis=2)
    assert np.allclose(band_contribution.sum(axis=2), h2)
    band_rows = [dict(animal=animal, roi=roi, depth_band=band,
                      first_layer=first, last_layer=last,
                      contribution=band_contribution[i, j, b])
                 for i, animal in enumerate(ANIMALS)
                 for j, roi in enumerate(ROIS)
                 for b, (band, first, last, _) in enumerate(BANDS)]
    pd.DataFrame(band_rows).to_csv(
        ROOT / 'source_data' / f'{MAIN_STEM}_band_contribution.tsv',
        sep='\t', index=False)
    band_fraction = band_contribution / h2[:, :, None]
    assert np.allclose(band_fraction.sum(axis=2), 1)
    fraction_rows = [dict(animal=animal, roi=roi, depth_band=band,
                          first_layer=first, last_layer=last,
                          percent=100 * band_fraction[i, j, b])
                     for i, animal in enumerate(ANIMALS)
                     for j, roi in enumerate(ROIS)
                     for b, (band, first, last, _) in enumerate(BANDS)]
    fraction_table = pd.DataFrame(fraction_rows)
    for stem in [MAIN_STEM, SUPPLEMENT_STEM]:
        fraction_table.to_csv(ROOT / 'source_data' / f'{stem}_band_percent.tsv',
                              sep='\t', index=False)
    return h2, contribution, band_fraction


def load_session_differentiation(SESSION_PATH, ROOT):
    raw = pd.read_csv(SESSION_PATH, sep='\t')
    sessions = raw[['subj', 'session']].drop_duplicates().sort_values(['subj', 'session'])
    assert raw.groupby(['subj', 'session', 'hemisphere']).size().eq(len(ROIS) * len(CALLS) * 2 * 20).all()
    keys = ['subj', 'session', 'ROI_Display', 'call_type', 'display_layer']
    session_beta = raw.groupby(keys + ['condition'], as_index=False).raw_beta.mean()
    paired = session_beta.pivot(index=keys, columns='condition', values='raw_beta')
    assert len(paired) == len(sessions) * len(ROIS) * len(CALLS) * 20 and paired.notna().all().all()
    delta = paired.Intact - paired.PhaseScrambled
    index = pd.MultiIndex.from_tuples(
        [(animal, session, roi, call, depth)
         for animal, session in sessions.itertuples(index=False, name=None)
         for roi in ROIS for call in CALLS for depth in range(1, 21)], names=keys)
    profiles = delta.reindex(index).to_numpy().reshape(len(sessions), len(ROIS), len(CALLS), 20)
    assert np.isfinite(profiles).all()
    deviations = np.square(profiles - profiles.mean(axis=2, keepdims=True)).sum(axis=2)
    numerator = deviations.sum(axis=2)
    denominator = np.square(profiles).sum(axis=(2, 3))
    assert (numerator > 0).all() and (denominator > 0).all()
    h2 = numerator / denominator
    band_fraction = np.stack(
        [deviations[:, :, first - 1:last].sum(axis=2) / numerator
         for _, first, last, _ in BANDS], axis=2)
    assert np.allclose(band_fraction.sum(axis=2), 1)
    h2_rows = [dict(animal=animal, session=session, roi=roi, h2=h2[i, j])
               for i, (animal, session) in enumerate(sessions.itertuples(index=False, name=None))
               for j, roi in enumerate(ROIS)]
    percent_rows = [dict(animal=animal, session=session, roi=roi,
                         depth_band=band, first_layer=first, last_layer=last,
                         percent=100 * band_fraction[i, j, b])
                    for i, (animal, session) in enumerate(sessions.itertuples(index=False, name=None))
                    for j, roi in enumerate(ROIS)
                    for b, (band, first, last, _) in enumerate(BANDS)]
    pd.DataFrame(h2_rows).to_csv(
        ROOT / 'source_data' / f'{SESSION_SUPPLEMENT_STEM}_h2.tsv', sep='\t', index=False)
    pd.DataFrame(percent_rows).to_csv(
        ROOT / 'source_data' / f'{SESSION_SUPPLEMENT_STEM}_band_percent.tsv',
        sep='\t', index=False)
    return sessions, h2, band_fraction


def render_session_supplement(SESSION_PATH, ROOT):
    sessions, h2, band_fraction = load_session_differentiation(SESSION_PATH, ROOT)
    fig = plt.figure(figsize=(183/25.4, 220/25.4))
    fig.subplots_adjust(left=.10, right=.90, top=.93, bottom=.08)
    grid = fig.add_gridspec(4, 2, width_ratios=[1.0, 2.15], hspace=.56, wspace=.35)
    c_axes = []
    for i, animal in enumerate(ANIMALS):
        mask = sessions.subj.eq(animal).to_numpy()
        session_h2 = h2[mask]
        session_fraction = band_fraction[mask]
        mean_fraction = session_fraction.mean(axis=0)
        assert np.allclose(mean_fraction.sum(axis=1), 1)
        bx = fig.add_subplot(grid[i, 0])
        for first, last, shade in [(0, 2, '#DCE9F4'), (3, 4, '#F3E7D7'),
                                   (5, 5, '#E9E2F1')]:
            bx.axhspan(first-.5, last+.5, color=shade, alpha=.55, zorder=0)
        jitter = np.linspace(-.18, .18, mask.sum())
        for roi_index in range(len(ROIS)):
            bx.scatter(session_h2[:, roi_index], roi_index + jitter,
                       color='#26384C', s=6, alpha=.35, linewidths=0)
        bx.errorbar(session_h2.mean(axis=0), range(6),
                    xerr=session_h2.std(axis=0, ddof=1) / np.sqrt(mask.sum()),
                    fmt='D', color='#26384C', markersize=4, capsize=2, lw=.9)
        bx.set_xlim(0, 1)
        bx.set_ylim(5.5, -.5)
        bx.set_yticks(range(6), ROIS)
        bx.set_xlabel('Whole-profile H²')
        bx.set_title(f'{animal.upper()} · {mask.sum()} sessions · mean ± SEM',
                     loc='left', fontsize=8)
        cx = fig.add_subplot(grid[i, 1])
        c_axes.append(cx)
        im = cx.imshow(mean_fraction, aspect='auto', cmap='magma', vmin=0,
                       vmax=1, interpolation='nearest')
        for edge in [2.5, 4.5]:
            cx.axhline(edge, color='white', lw=2.4)
        for roi_index in range(len(ROIS)):
            for band_index in range(len(BANDS)):
                value = mean_fraction[roi_index, band_index]
                cx.text(band_index, roi_index, f'{value:.1%}',
                        ha='center', va='center', fontsize=6.5,
                        color='black' if value > .60 else 'white')
        cx.set_yticks(range(6), ROIS)
        cx.set_xticks(range(3), [f'{band}\nL{first}–L{last}'
                                   for band, first, last, _ in BANDS])
        cx.set_title(f'{animal.upper()} · session-mean depth-band shares',
                     loc='left', fontsize=8)
        if i == 3:
            cx.set_xlabel('Cortical-depth range')
    fig.colorbar(im, ax=c_axes, label='Share of H² (%)',
                 ticks=np.arange(0, 1.01, .2),
                 format=mpl.ticker.PercentFormatter(1), fraction=.025, pad=.02)
    fig.text(.02, .97, 'Session-level call-type differentiation by depth band',
             fontsize=10, fontweight='bold', va='top')
    for ext in ['svg', 'pdf', 'png', 'tiff']:
        fig.savefig(ROOT / 'figures' / f'{SESSION_SUPPLEMENT_STEM}.{ext}',
                    dpi=600 if ext in ['png', 'tiff'] else None)
    plt.close(fig)


def main(animal_profiles, session_profiles, group_statistics, group_pairs, output_dir, main_only=False):
    ROOT = Path(output_dir)
    for part in ['source_data', 'figures', 'qc']:
        (ROOT / part).mkdir(parents=True, exist_ok=True)
    a = load_animal_profiles(animal_profiles, ROOT)
    h2, contribution, band_fraction = compute_differentiation(a, ROOT)

    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 7, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig = plt.figure(figsize=(220/25.4, 175/25.4))
    fig.subplots_adjust(left=.10, right=.92, top=.91, bottom=.09)
    outer = fig.add_gridspec(2, 1, height_ratios=[3.1, 1.5], hspace=.55)
    ax_a = outer[0].subgridspec(2, 3, hspace=.65, wspace=.40)
    depth = np.arange(1, 21)
    a_axes = []
    for k, roi in enumerate(ROIS):
        ax = fig.add_subplot(ax_a[k//3, k%3])
        a_axes.append(ax)
        for c, call in enumerate(CALLS):
            vals = a[:, k, c, :]
            mean = vals.mean(axis=0)
            sem = vals.std(axis=0, ddof=1)/2
            ax.fill_between(depth, mean-sem, mean+sem, color=COLORS[c], alpha=.10, linewidth=0)
            ax.plot(depth, mean, color=COLORS[c], lw=1.2, label=call)
        ax.axhline(0, color='#999999', lw=.5)
        ax.set_title(roi, fontsize=8)
        ax.set_xlim(.5, 20.5)
        ax.set_xticks([1, 10, 20])
        ax.tick_params(axis='x', pad=15)
        if k == 4: ax.set_xlabel('Cortical depth (superficial → deep)')
        if k%3 == 0: ax.set_ylabel('Δβ (Intact − PS)')
        for band, first, last, grey in BANDS:
            ax.add_patch(Rectangle((first-.5, -.105), last-first+1, .06,
                                   transform=ax.get_xaxis_transform(),
                                   facecolor=grey, edgecolor='none', clip_on=False))
    handles = [plt.Line2D([0], [0], color=color, lw=1.5) for color in COLORS]
    legend_y = (a_axes[0].get_position().y0 + a_axes[3].get_position().y1) / 2 - .025
    fig.legend(handles, CALLS, loc='center', ncol=4, bbox_to_anchor=(.5, legend_y), frameon=False)

    bottom = outer[1].subgridspec(1, 3, width_ratios=[1.0, 1.25, 1.65], wspace=.55)
    ax_b = fig.add_subplot(bottom[0])
    for first, last, shade in [(0, 2, '#DCE9F4'), (3, 4, '#F3E7D7'),
                               (5, 5, '#E9E2F1')]:
        ax_b.axhspan(first-.5, last+.5, color=shade, alpha=.55, zorder=0)
    ax_b.errorbar(h2.mean(axis=0), range(6), xerr=h2.std(axis=0, ddof=1)/2,
                  fmt='o', color='#26384C', markersize=5, capsize=2.5, lw=.9)
    ax_b.set_yticks(range(6), ROIS)
    ax_b.set_xlabel('Whole-profile H²')
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(5.5, -.5)

    ax_c = fig.add_subplot(bottom[1])
    au_mean = h2[:, :3].mean(axis=1)
    other_mean = h2[:, 3:].mean(axis=1)
    stats = pd.read_csv(group_statistics, sep='\t')
    contrast = stats.set_index('test_id').loc['au_group_vs_other_rois']
    source_pairs = pd.read_csv(group_pairs, sep='\t')
    assert np.allclose(source_pairs.au_mean_h2, au_mean)
    assert np.allclose(source_pairs.other_mean_h2, other_mean)
    p_value = float(contrast.p_two_sided_exact_uncorrected)
    stars = '***' if p_value < .001 else '**' if p_value < .01 else '*' if p_value < .05 else 'ns'
    for i, animal in enumerate(ANIMALS):
        ax_c.plot([0, 1], [au_mean[i], other_mean[i]], color=AU_COLORS[i],
                  marker='o', markersize=2.6, linewidth=.8, alpha=.65,
                  label=animal.upper())
    for x, values in [(0, au_mean), (1, other_mean)]:
        ax_c.errorbar(x, values.mean(), yerr=values.std(ddof=1)/2,
                      fmt='_', color='#202020', markersize=13, markeredgewidth=1.7,
                      capsize=3, capthick=1.3, lw=1.3, zorder=4,
                      label='Mean ± SEM' if x == 0 else '_nolegend_')
    ax_c.set_xticks([0, 1], ['AU-C, AU-R, AU-L', 'LS-C, LS-R, LIT'])
    ax_c.set_xlim(-.2, 1.2)
    ax_c.set_ylim(0, .82)
    ax_c.set_ylabel('Call-type differentiation (H²)')
    ax_c.plot([0, 0, 1, 1], [.63, .65, .65, .63], color='#202020', lw=.8)
    ax_c.text(.5, .66, stars, ha='center', va='bottom', fontsize=12)
    ax_c.text(.98, .98, 'n = 4 animals', transform=ax_c.transAxes,
              ha='right', va='top', fontsize=6)
    ax_c.legend(loc='lower left', ncol=2, frameon=False, fontsize=5.7,
                handlelength=1.2, columnspacing=.6)

    ax_d = fig.add_subplot(bottom[2])
    group_c = band_fraction.mean(axis=0)
    assert np.allclose(group_c.sum(axis=1), 1)
    im = ax_d.imshow(group_c, aspect='auto', cmap='magma', vmin=0,
                     vmax=.7, interpolation='nearest')
    for edge in [2.5, 4.5]:
        ax_d.axhline(edge, color='white', lw=2.4)
    ax_d.set_yticks(range(6), ROIS)
    ax_d.set_xticks(range(3), [f'{band}\nL{first}–L{last}'
                               for band, first, last, _ in BANDS])
    ax_d.set_xlabel('Cortical-depth range')
    fig.colorbar(im, ax=ax_d, label='Share of H² (%)',
                 ticks=np.arange(0, .71, .1), format=mpl.ticker.PercentFormatter(1),
                 fraction=.032, pad=.02)
    a_top = outer[0].get_position(fig).y1 + .035
    fig.text(.005, a_top, 'A', fontsize=12, fontweight='bold', va='bottom')
    fig.text(.055, a_top, 'Depth-resolved modification effects',
             fontsize=8, fontweight='bold', va='bottom')
    fig.text(.90, a_top, 'Mean ± SEM across four animals',
             fontsize=6.5, color='#555555', ha='right', va='bottom')
    bottom_top = outer[1].get_position(fig).y1 + .035
    fig.text(.005, bottom_top, 'B', fontsize=12, fontweight='bold', va='bottom')
    fig.text(.055, bottom_top, 'Regional differentiation',
             fontsize=8, fontweight='bold', va='bottom')
    fig.text(ax_c.get_position().x0, bottom_top, 'C',
             fontsize=12, fontweight='bold', va='bottom')
    fig.text(ax_c.get_position().x0 + .025, bottom_top, 'AU versus other ROIs',
             fontsize=8, fontweight='bold', va='bottom')
    fig.text(ax_d.get_position().x0, bottom_top, 'D',
             fontsize=12, fontweight='bold', va='bottom')
    fig.text(ax_d.get_position().x0 + .025, bottom_top, 'Relative depth-band contributions',
             fontsize=8, fontweight='bold', va='bottom')
    for ext in ['svg', 'pdf', 'png', 'tiff']:
        fig.savefig(ROOT / 'figures' / f'{MAIN_STEM}.{ext}',
                    dpi=600 if ext in ['png', 'tiff'] else None)
    plt.close(fig)

    if main_only:
        return

    supplement = plt.figure(figsize=(183/25.4, 220/25.4))
    supplement.subplots_adjust(left=.10, right=.90, top=.93, bottom=.08)
    grid = supplement.add_gridspec(4, 2, width_ratios=[1.0, 2.15], hspace=.56, wspace=.35)
    for i, animal in enumerate(ANIMALS):
        bx = supplement.add_subplot(grid[i, 0])
        for first, last, shade in [(0, 2, '#DCE9F4'), (3, 4, '#F3E7D7'),
                                   (5, 5, '#E9E2F1')]:
            bx.axhspan(first-.5, last+.5, color=shade, alpha=.55, zorder=0)
        bx.scatter(h2[i], range(6), color='#26384C', s=22)
        bx.set_xlim(0, 1)
        bx.set_ylim(5.5, -.5)
        bx.set_yticks(range(6), ROIS)
        bx.set_xlabel('Whole-profile H²')
        bx.set_title(f'{animal.upper()} · whole profile', loc='left', fontsize=8)
        cx = supplement.add_subplot(grid[i, 1])
        cim = cx.pcolormesh(np.arange(4) - .5, np.arange(7) - .5,
                            band_fraction[i], cmap='magma', vmin=0, vmax=1,
                            shading='flat', edgecolors='face', linewidth=0,
                            antialiased=False)
        cx.set_xlim(-.5, 2.5)
        cx.set_ylim(5.5, -.5)
        for edge in [2.5, 4.5]:
            cx.axhline(edge, color='white', lw=2.4)
        for roi_index in range(len(ROIS)):
            for band_index in range(len(BANDS)):
                value = band_fraction[i, roi_index, band_index]
                cx.text(band_index, roi_index, f'{value:.1%}',
                        ha='center', va='center', fontsize=6.5,
                        color='black' if value > .60 else 'white')
        cx.set_yticks(range(6), ROIS)
        cx.set_xticks(range(3), [f'{band}\nL{first}–L{last}'
                                   for band, first, last, _ in BANDS])
        cx.set_title(f'{animal.upper()} · relative depth-band contributions',
                     loc='left', fontsize=8)
        if i == 3:
            cx.set_xlabel('Cortical-depth range')
    supplement.colorbar(cim, ax=supplement.axes[1::2], label='Share of H² (%)',
                        ticks=np.arange(0, 1.01, .2),
                        format=mpl.ticker.PercentFormatter(1), fraction=.025, pad=.02)
    supplement.text(.02, .97, 'Individual call-type differentiation by depth band',
                    fontsize=10, fontweight='bold', va='top')
    for ext in ['svg', 'pdf', 'png', 'tiff']:
        supplement.savefig(ROOT / 'figures' / f'{SUPPLEMENT_STEM}.{ext}',
                           dpi=600 if ext in ['png', 'tiff'] else None)
    plt.close(supplement)
    render_session_supplement(session_profiles, ROOT)
    print('Saved main figure, animal supplement, and session supplement')


if __name__ == '__main__':
    args = parse_args()
    main(args.animal_profiles, args.session_profiles, args.group_statistics,
         args.group_pairs, args.output_dir, main_only=args.main_only)
