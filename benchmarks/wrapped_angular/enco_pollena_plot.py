"""Plot paired Brier-score differences and single-site deletion ranges at Pollena."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


TEXT, MUTED, GRID = "#182F40", "#456176", "#D4DEE5"
MODES = (("crosswind-polar", "Original", "#006C69"), ("normalized-transport", "Normalized", "#6C459B"),
         ("tapered-advection", "Tapered", "#AD4825"))
LAWS = (("uniform", "Uniform fraction"), ("high", "High fraction"), ("empirical", "Other-site ratios"))
PANELS = (("complete", "36 other sums"), ("with_minima", "36 sums + 86 reported minima"))


def plot(folder, output):
    rows = pd.read_csv(folder/"scores.csv")
    data = rows.set_index(["observed_part", "panel", "law", "mode"])
    if len(data) != 60 or not data.index.is_unique or not (data.sites == 37).all():
        raise ValueError("Inconsistent paired results")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    fig.subplots_adjust(left=.176, right=.976, top=.723, bottom=.164, hspace=.44, wspace=.085)
    for i, (panel, description) in enumerate(PANELS):
        for j, (part, title) in enumerate((("main", "Main sequence revealed"), ("ash", "Late ash revealed"))):
            ax = axes[i, j]
            ax.set_xlim(-.08, .145)
            ax.set_ylim(2.52, -.52)
            for x in (-.05, .05, .10):
                ax.axvline(x, color=GRID, lw=.8, zorder=0)
            ax.axvline(0., color=TEXT, lw=1.25, zorder=1)
            for y in (.5, 1.5):
                ax.axhline(y, color=GRID, lw=.55, zorder=0)
            for y, (law, _) in enumerate(LAWS):
                for (mode, _, color), shift in zip(MODES, (-.21, 0., .21), strict=True):
                    r = data.loc[part, panel, law, mode]
                    ax.hlines(y+shift, r.deletion_low, r.deletion_high, color=color, lw=2., zorder=2)
                    ax.vlines([r.deletion_low, r.deletion_high], y+shift-.045, y+shift+.045, color=color,
                              lw=.85, zorder=2)
                    ax.scatter(r.mean_difference, y+shift, color=color, edgecolor="white",
                               linewidth=.55, s=33., zorder=3)
            left = np.array([0., 1., 2.])
            ax.set_yticks(left, [v[1] for v in LAWS] if not j else [""]*3)
            ax.set_xticks([-.05, 0., .05, .10], ["−0.05", "0", "+0.05", "+0.10"])
            ax.tick_params(axis="y", length=0., pad=12, labelsize=10, colors=TEXT)
            ax.tick_params(axis="x", length=0., pad=4, labelsize=9, colors=MUTED)
            if not i:
                ax.set_title(title, color=TEXT, fontsize=13, weight="bold", loc="left", pad=31)
            if not j:
                ax.text(0., 1.055, description, transform=ax.transAxes, weight="bold", size=10.5, color=MUTED)
            ax.spines[:].set_visible(False)
    fig.text(.038, .963, "Which part of the Pollena deposit is known?", size=19, weight="bold", color=TEXT, va="top")
    fig.text(.038, .906, "Mean Brier score minus the threshold score at 37 complete sections",
             size=12, color=TEXT, va="top")
    handles = [Line2D([], [], color=c, marker="o", ms=5., label=label) for _, label, c in MODES]
    fig.legend(handles=handles, bbox_to_anchor=(.029, .874), loc="upper left", ncol=3, frameon=False,
               labelcolor=TEXT, fontsize=10.5, columnspacing=2.)
    fig.text(.038, .096, "Negative values favor the listed method. Lines show the range after deleting one scored site at a time.",
             color=TEXT, size=10.4, va="top")
    fig.text(.038, .056, "Taking the part as the whole scores 0.108 for the main sequence and 0.892 for late ash. "
             "The plotted differences use fixed predictions.", color=MUTED, size=9.4, va="top")
    fig.savefig(output, facecolor="white", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.input, args.output)
