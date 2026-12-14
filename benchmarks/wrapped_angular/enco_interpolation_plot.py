"""Model-specific Enco probability bounds before and after vertex integration."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, NullLocator
import numpy as np
import pandas as pd


LABELS = {"crosswind-polar": "Original", "normalized-transport": "Normalized",
          "tapered-advection": "Tapered"}
HEADINGS = ("100 km³", "10,000 km³", "1,000,000 km³", "Earth volume")
COLORS = ("#70457D", "#006B6A", "#AD472A")
TEXT, GRAY, GRID = "#1F3042", "#73879A", "#D2DCE5"


def plot(folder, output):
    decisions = pd.read_csv(folder/"decisions.csv")
    trials = pd.read_csv(folder/"comparison.csv")
    thresholds = sorted(decisions.threshold_km3.unique())
    if (len(thresholds) != 4 or thresholds[:3] != [100., 1.e4, 1.e6] or len(decisions) != 12
            or len(trials) != 64 or set(decisions["mode"]) != set(LABELS)
            or decisions.duplicated(["mode", "threshold_km3"]).any()):
        raise ValueError("Expected both candidate trials and all twelve historical Enco decisions")
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.))
    fig.subplots_adjust(left=.126, right=.976, bottom=.173, top=.787, hspace=.74, wspace=.42)
    for ax, threshold, title in zip(axes.flat, thresholds, HEADINGS, strict=True):
        r = decisions[decisions.threshold_km3 == threshold].set_index("mode").loc[list(LABELS)]
        q = trials[np.isclose(trials.threshold_km3, threshold, rtol=1.e-12, atol=0.)]
        if len(q) != 16 or not (r.lower > 0.).all() or not (r.upper >= r.lower).all():
            raise ValueError("Incomplete or invalid probability limits")
        first = int(np.floor(np.log10(r.lower.min())))
        span = -first
        stride = max(1, int(np.ceil(span/6)))
        ax.set_xscale("log")
        ax.set_xlim(10.**(first-.04*span), 10.**(.04*span))
        ax.set_xticks(10.**np.arange(0, first-1, -stride))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(np.arange(3), list(LABELS.values()))
        ax.set_ylim(2.47, -.47)
        ax.grid(axis="x", color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", labelsize=10., colors=TEXT, length=0., pad=6.)
        ax.set_title(title, loc="left", color=TEXT, weight="bold", fontsize=12.5, pad=8.)
        ax.axvline(.025, color=GRAY, linewidth=1.4, linestyle="--", zorder=1)
        for j, (mode, row) in enumerate(r.iterrows()):
            c = COLORS[j]
            if j:
                old = q[q["mode"] == mode].previous_combined.min()
                if old+1.e-12 < row.upper or old < row.lower:
                    raise ArithmeticError("Old combined bound should bracket the new interval")
                ax.plot([row.upper, old], [j, j], color=GRAY, linewidth=1.6, zorder=2)
                ax.plot([old], [j], color=GRAY, marker="|", markersize=14,
                        markeredgewidth=1.8, zorder=3)
            ax.plot([row.lower, row.upper], [j, j], color=c, linewidth=3.4, marker="o",
                    markersize=6., solid_capstyle="round", zorder=4)
    fig.text(.035, .963, "Enco model probabilities of exceeding four volume thresholds",
             fontsize=17.2, weight="bold", color=TEXT, va="top")
    fig.text(.035, .91, "All 225,792 labels in each law. Each panel uses its own logarithmic scale.",
             fontsize=11.7, color=TEXT, va="top")
    legend = [Line2D([], [], color=TEXT, lw=3., marker="o", ms=5., label="Lower and upper limits"),
              Line2D([], [], color=GRAY, lw=1.5, marker="|", markeredgewidth=1.8, ms=12.,
                     label="Earlier candidate upper limit"),
              Line2D([], [], color=GRAY, ls="--", lw=1.5, label="Probability 0.025")]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(.026, .061), ncol=3,
               frameon=False, fontsize=10.8, labelcolor=TEXT, columnspacing=2.8)
    fig.text(.035, .031, "The original upper limit is the trivial bound of one. The lower limits come from the same 32-sector calculation.",
             color=TEXT, fontsize=10.2)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    plot(args.input, args.output)
