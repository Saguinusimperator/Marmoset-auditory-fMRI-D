"""Render the animal-level AU-versus-other-ROI H² supplementary comparison."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='H² TSV containing animal_roi_h2 records.')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--render-only', action='store_true')
    return parser.parse_args()


STEM = "au_group_call_differentiation"
ANIMALS = ("f5", "m2", "m3", "m4")
ROIS = ("AU-C", "AU-L", "AU-R", "LS-C", "LIT", "LS-R")
COLORS = ("#0F4D92", "#E28E2C", "#7C6CCF", "#42949E")


def main(source_path, output_dir, render_only: bool = False) -> None:
    SOURCE = Path(source_path)
    ROOT = Path(output_dir)
    for part in ['source_data', 'statistics', 'figures']:
        (ROOT / part).mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(SOURCE, sep="\t")
    data = data.loc[data.record_type.eq("animal_roi_h2")]
    matrix = data.pivot(index="animal", columns="roi", values="h2").reindex(
        index=ANIMALS, columns=ROIS
    )
    if matrix.shape != (4, 6) or matrix.isna().any().any():
        raise ValueError("Expected four animals and six H² values per animal")
    values = matrix.to_numpy(float)
    au_mean = values[:, :3].mean(axis=1)
    other_mean = values[:, 3:].mean(axis=1)
    difference = au_mean - other_mean
    pairs = pd.DataFrame({
        "animal": ANIMALS, "au_mean_h2": au_mean,
        "other_mean_h2": other_mean, "au_minus_other_h2": difference,
    })

    allocations = tuple(combinations(range(6), 3))
    row_null = np.array([
        [row[list(chosen)].mean() - row[[j for j in range(6) if j not in chosen]].mean()
         for chosen in allocations]
        for row in values
    ])
    null = sum(np.ix_(*row_null)) / len(values)
    observed = float(difference.mean())
    p_two_sided = float(np.mean(np.abs(null) >= abs(observed) - 1e-15))
    stats = pd.DataFrame([{
        "test_id": "au_group_vs_other_rois", "observed_mean_difference": observed,
        "p_two_sided_exact_uncorrected": p_two_sided,
        "n_unique_allocations": null.size, "n_animals_positive": int(np.sum(difference > 0)),
    }])
    stats_path = ROOT / "statistics" / f"{STEM}.tsv"
    if not render_only:
        pairs.to_csv(ROOT / "source_data" / f"{STEM}.tsv", sep="\t", index=False)
        stats.to_csv(stats_path, sep="\t", index=False)
    contrast_result = pd.read_csv(stats_path, sep="\t").set_index("test_id").loc[
        "au_group_vs_other_rois"
    ]
    p_display = float(contrast_result.p_two_sided_exact_uncorrected)
    if not np.isclose(p_display, p_two_sided):
        raise ValueError("Figure statistics do not match the current H² data")
    stars = "***" if p_display < 0.001 else "**" if p_display < 0.01 else "*" if p_display < 0.05 else ""

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(89 / 25.4, 68 / 25.4), layout="constrained")
    for index, animal in enumerate(ANIMALS):
        ax.plot([0, 1], [au_mean[index], other_mean[index]], color=COLORS[index],
                marker="o", markersize=2.6, linewidth=0.75, alpha=0.48,
                label=animal.upper(), zorder=2)
    for position, sample in ((0, au_mean), (1, other_mean)):
        sem = sample.std(ddof=1) / np.sqrt(len(sample))
        ax.errorbar(position, sample.mean(), yerr=sem, color="#202020",
                    marker="_", markersize=18, markeredgewidth=2.1,
                    capsize=4, capthick=1.8, linewidth=1.8,
                    elinewidth=1.8,
                    label="Mean ± SEM" if position == 0 else "_nolegend_",
                    zorder=4)
    ax.set_xticks([0, 1], ["AU-C, AU-R, AU-L", "LS-C, LS-R, LIT"])
    ax.set_xlabel("ROIs")
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(0, 0.82)
    ax.set_ylabel("Call-type differentiation (H²)")
    ax.set_title("AU group versus remaining ROIs", fontsize=8)
    if stars:
        ax.plot([0, 0, 1, 1], [0.63, 0.65, 0.65, 0.63],
                color="#202020", linewidth=0.9)
        ax.text(0.5, 0.67, stars, ha="center", va="bottom", fontsize=10)
    ax.text(0.98, 0.97, f"Exact p = {p_display:.5f}\nn = 4 animals",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
    ax.tick_params(axis="x", labelsize=6)
    ax.legend(loc="lower left", ncol=2, frameon=False, fontsize=5.8,
              handlelength=1.4, columnspacing=0.8, markerscale=0.45)
    for suffix, dpi in (("svg", None), ("pdf", None), ("png", 300), ("tiff", 600)):
        fig.savefig(ROOT / "figures" / f"{STEM}.{suffix}", dpi=dpi)
    plt.close(fig)
    print(pairs.to_string(index=False))
    print(stats.to_string(index=False))


if __name__ == "__main__":
    args = parse_args()
    main(args.input, args.output_dir, render_only=args.render_only)
