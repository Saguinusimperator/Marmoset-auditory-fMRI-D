"""Exploratory animal-level AU versus remaining-ROI CBV model advantage."""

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
    parser.add_argument('--input', required=True, type=Path, help='Animal model-score TSV.')
    parser.add_argument('--output-dir', required=True, type=Path)
    return parser.parse_args()


STEM = "cbv_au_model_advantage_contrast"
ROIS = ("AU-C", "AU-R", "AU-L", "LS-C", "LS-R", "LIT")
COLORS = {"f5": "#0F4D92", "m2": "#E28E2C", "m3": "#7C6CCF", "m4": "#42949E"}


def main(input_file, output_dir) -> None:
    INPUT = Path(input_file)
    ROOT = Path(output_dir)
    for part in ['source_data', 'statistics', 'figures']:
        (ROOT / part).mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT, sep="\t")
    data["delta_rho"] = data.rho_call - data.rho_modification
    matrix = data.pivot(index="animal", columns="roi", values="delta_rho").reindex(
        index=tuple(COLORS), columns=ROIS
    )
    if matrix.shape != (4, 6) or matrix.isna().any().any():
        raise ValueError("Expected four animals and six ROI model advantages")
    values = matrix.to_numpy(float)
    au = values[:, :3].mean(axis=1)
    other = values[:, 3:].mean(axis=1)
    difference = au - other
    observed = float(difference.mean())

    # Six ROI labels are exchangeable within each animal. A 3-versus-3 split
    # has 20 unique allocations per animal, so all 20^4 can be enumerated.
    allocations = tuple(combinations(range(6), 3))
    row_null = np.array([
        [row[list(chosen)].mean() - row[[i for i in range(6) if i not in chosen]].mean()
         for chosen in allocations]
        for row in values
    ])
    null = sum(np.ix_(*row_null)) / len(values)
    p_two_sided = float(np.mean(np.abs(null) >= abs(observed) - 1e-15))
    source = pd.DataFrame({
        "animal": matrix.index, "au_delta_rho": au,
        "remaining_delta_rho": other, "au_minus_remaining": difference,
    })
    source.to_csv(ROOT / "source_data" / f"{STEM}.tsv", sep="\t", index=False)
    stats = pd.DataFrame([{
        "test_id": "au_vs_remaining_exploratory", "observed_mean_difference": observed,
        "p_two_sided_exact_uncorrected": p_two_sided,
        "n_unique_allocations": null.size, "n_animals_positive": int(np.sum(difference > 0)),
    }])
    stats.to_csv(ROOT / "statistics" / f"{STEM}.tsv", sep="\t", index=False)

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(89 / 25.4, 69 / 25.4), layout="constrained")
    for i, animal in enumerate(matrix.index):
        ax.plot([0, 1], [au[i], other[i]], color=COLORS[animal], marker="o",
                markersize=2.6, linewidth=0.75, alpha=0.48,
                label=animal.upper(), zorder=2)
    for position, sample in ((0, au), (1, other)):
        ax.errorbar(position, sample.mean(), yerr=sample.std(ddof=1) / 2,
                    color="#202020", marker="_", markersize=18,
                    markeredgewidth=2.1, capsize=4, capthick=1.8,
                    linewidth=1.8, elinewidth=1.8, zorder=4)
    ax.axhline(0, color="#B0B0B0", linewidth=0.8, zorder=0)
    ax.plot([0, 0, 1, 1], [0.31, 0.33, 0.33, 0.31], color="#202020", linewidth=0.9)
    ax.text(0.5, 0.34, "*", ha="center", va="bottom", fontsize=12)
    ax.text(0.5, 0.41, f"p = {p_two_sided:.4f} (exploratory, uncorrected)",
            ha="center", va="bottom", fontsize=6.1)
    ax.set_xticks([0, 1], ["AU-C, AU-R, AU-L", "LS-C, LS-R, LIT"])
    ax.set_xlabel("ROIs")
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(-0.45, 0.52)
    ax.set_ylabel("Model correspondence difference (Δρ)")
    ax.set_title("AU versus remaining ROIs", fontsize=8)
    ax.tick_params(axis="x", labelsize=6)
    ax.legend(loc="lower left", ncol=2, frameon=False, fontsize=5.8,
              handlelength=1.4, columnspacing=0.8)
    for suffix, dpi in (("svg", None), ("pdf", None), ("png", 300), ("tiff", 600)):
        fig.savefig(ROOT / "figures" / f"{STEM}.{suffix}", dpi=dpi)
    plt.close(fig)
    print(source.to_string(index=False))
    print(stats.to_string(index=False))


if __name__ == "__main__":
    args = parse_args()
    main(args.input, args.output_dir)
