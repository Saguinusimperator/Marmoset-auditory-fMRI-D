"""Supplementary CBV depth-profile RSA plot of animal-level AU–LS–LIT advantage."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Animal macroregion-value CSV.')
    parser.add_argument('--tests', required=True, type=Path, help='Group trend-test CSV.')
    parser.add_argument('--output-dir', required=True, type=Path)
    return parser.parse_args()


STEM = "cbv_depth_profile_model_regional_shift"
GROUPS = ("AU", "LS", "LIT")
COLORS = ("#0F4D92", "#E28E2C", "#7C6CCF", "#42949E")


def main(input_file, tests_file, output_dir) -> None:
    INPUT = Path(input_file)
    TESTS = Path(tests_file)
    ROOT = Path(output_dir)
    for part in ['source_data', 'figures']:
        (ROOT / part).mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT)
    data = data.loc[data.figure.eq("figure6c")].copy()
    matrix = data.pivot(index="animal", columns="group", values="value").reindex(columns=GROUPS)
    if matrix.shape != (4, 3) or matrix.isna().any().any():
        raise ValueError("Expected four CBV animals and AU, LS, LIT values")
    values = matrix.to_numpy(float)
    means = values.mean(axis=0)
    sem = values.std(axis=0, ddof=1) / np.sqrt(4)
    test = pd.read_csv(TESTS).set_index("figure").loc["figure6c"]
    if not np.allclose(means, [test.mean_au, test.mean_ls, test.mean_lit]):
        raise ValueError("Plot values do not match the Page trend statistics")
    if int(test.animals_strictly_decreasing) != int(np.sum(np.all(np.diff(values, axis=1) < 0, axis=1))):
        raise ValueError("Animal-level trend count does not match the statistics")
    source = matrix.reset_index().rename(columns={
        "AU": "delta_rho_au", "LS": "delta_rho_ls", "LIT": "delta_rho_lit"
    })
    source.to_csv(ROOT / "source_data" / f"{STEM}.tsv", sep="\t", index=False)

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(89 / 25.4, 72 / 25.4), layout="constrained")
    x = np.arange(3)
    for i, animal in enumerate(matrix.index):
        ax.plot(x, values[i], color=COLORS[i], marker="o", markersize=3.8,
                linewidth=1.15, alpha=0.88, label=animal.upper(), zorder=2)
    ax.errorbar(x, means, yerr=sem, color="#1E242B", marker="D", markersize=4,
                linewidth=1.4, capsize=2.7, label="Mean ± SEM", zorder=4)
    ax.axhline(0, color="#B0B0B0", linewidth=0.8, zorder=0)
    ax.set_xticks(x, GROUPS)
    ax.set_xlim(-0.2, 2.2)
    ax.set_ylim(-0.6, 0.43)
    ax.set_ylabel("Model correspondence difference (Δρ)")
    ax.set_title("CBV depth-profile model correspondence", fontsize=8)
    ax.text(0.98, 0.97,
            f"Page's L = {int(test.page_l_decreasing)}\n"
            f"Holm-adjusted p = {test.p_two_sided_holm_four_figures:.4f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.2)
    ax.legend(loc="lower left", ncol=3, frameon=False, fontsize=5.8,
              handlelength=1.5, columnspacing=1.0)
    for suffix, dpi in (("svg", None), ("pdf", None), ("png", 300), ("tiff", 600)):
        fig.savefig(ROOT / "figures" / f"{STEM}.{suffix}", dpi=dpi)
    plt.close(fig)
    print(source.to_string(index=False))
    print(test[["page_l_decreasing", "p_two_sided", "p_two_sided_holm_four_figures"]])


if __name__ == "__main__":
    args = parse_args()
    main(args.input, args.tests, args.output_dir)
