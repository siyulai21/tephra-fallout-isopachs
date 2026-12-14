"""Plot one-sided and paired bounds for the continuous-volume study."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CASES = {"mocho-enco": "Enco", "mocho-pirehueico": "Pirehueico"}
MODES = {
    "crosswind-polar": ("Original", "#4e6175"),
    "normalized-transport": ("Normalized", "#a34815"),
    "tapered-advection": ("Tapered", "#046b67"),
}
THRESHOLDS = ("100 km³", "10,000 km³", "1,000,000 km³", "Earth volume")
INK = "#192f42"


def draw(lower, comparison, output):
    levels = np.sort(lower.threshold_km3.unique())
    if len(levels) != 4 or len(lower) != 24 or len(comparison) != 32:
        raise ValueError("Expected both surveys, all three kernels, two meshes and four thresholds")
    keys = ["slug", "mode", "threshold_km3"]
    floors = lower.set_index(keys)
    ceilings = comparison[comparison.level == 1].set_index(keys)
    if not (floors.index.is_unique and ceilings.index.is_unique and len(ceilings) == 16):
        raise ValueError("Duplicate or missing survey, transport or threshold")
    fig, axes = plt.subplots(4, 2, figsize=(12.8, 8.7), dpi=165, sharex="row")
    fig.subplots_adjust(left=.179, right=.96, bottom=.142, top=.815, hspace=.47, wspace=.10)
    fig.text(.043, .934, "Model probability that the whole deposit exceeds each volume",
             color=INK, fontsize=18, weight="bold")
    fig.text(.043, .89, "Each bar spans a mathematical lower and upper bound. "
             "An arrow means only the lower bound was calculated.",
             color=INK, fontsize=11)
    for i, (threshold, title) in enumerate(zip(levels, THRESHOLDS, strict=True)):
        lo = lower.loc[lower.threshold_km3 == threshold, "lower_probability"].min()
        step = max(1, int(np.ceil(-np.log10(lo)/6.)))
        ticks = np.arange(0, np.log10(lo)-step, -step).astype(int)
        for j, (slug, survey) in enumerate(CASES.items()):
            ax = axes[i, j]
            ax.set_xscale("log")
            ax.set_xticks(10.**ticks)
            ax.set_xticklabels(["1" if t == 0 else rf"$10^{{{t}}}$" for t in ticks])
            ax.set_xlim(10.**(ticks[-1]-.15*step), 10.**(.14*step))
            ax.set_ylim(-.52, 2.53)
            ax.set_yticks([2, 1, 0], [m[0] for m in MODES.values()] if not j else [])
            ax.tick_params(axis="both", which="both", length=0, labelbottom=True, pad=5, colors=INK)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(True, axis="x", which="major", color="#dfe8ed", linewidth=1.)
            ax.axvline(.025, color="#738188", ls=(0, (2., 2.5)), lw=1.3)
            if i == 0:
                ax.set_title(survey, weight="bold", fontsize=13, color=INK, pad=11)
            if j == 0:
                ax.set_ylabel(title, rotation=90, weight="bold", fontsize=10., color=INK, labelpad=15)
            for y, (mode, (_, colour)) in zip([2, 1, 0], MODES.items(), strict=True):
                key = (slug, mode, threshold)
                left = floors.loc[key, "lower_probability"]
                if mode == "crosswind-polar":
                    right = 1.
                else:
                    right = ceilings.loc[key, "upper_probability"]
                    if left != ceilings.loc[key, "lower_probability"]:
                        raise ValueError("Different lower values at paired thresholds")
                if not 0. < left <= right <= 1.:
                    raise ValueError("Crossed or impossible probability bounds")
                ax.plot([left, right], [y, y], color=colour, lw=3.5, solid_capstyle="butt")
                ax.plot(left, y, "|", markeredgewidth=1.8, markersize=10., color=colour)
                if mode == "crosswind-polar":
                    ax.plot(1., y, ">", markersize=7., color=colour)
                else:
                    ax.plot(right, y, "|", markeredgewidth=1.8, markersize=10., color=colour)
    fig.text(.043, .065, "The dashed line marks 0.025. Each row uses a different logarithmic probability scale, "
             "shared across both surveys.", color=INK, fontsize=10.)
    fig.text(.043, .032, "Earth volume is 1.083 × 10¹² km³. The calculations include every mixture component "
             "before screening.", color=INK, fontsize=10.)
    fig.savefig(output, metadata={"Software": "tephra-fallout-isopachs"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(pd.read_csv(args.tables / "lower.csv"), pd.read_csv(args.tables / "comparison.csv"), args.output)


if __name__ == "__main__":
    main()
