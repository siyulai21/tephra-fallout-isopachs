"""Compare scores under ordinary and connected-set withholding at Pollena."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .enco_pollena_plot import GRID, MODES, MUTED, TEXT


LAWS = (("main_high", "Main share Beta(3, 1)"), ("ash_high", "Main share Beta(1, 3)"),
        ("uniform", "Uniform share"), ("fitted", "Training beta"),
        ("weighted_ratios", "Reweighted shares"), ("empirical", "Equal-weight shares"))
PANELS = (("complete", "Complete sections only"),
          ("with_minima", "Complete sections and minima fitted at their reported values"))
REVEALS = (("main", "Main sequence revealed"), ("ash", "Late ash revealed"))


def plot(folder, output):
    rows = pd.read_csv(folder/"scores.csv")
    data = rows.set_index(["panel", "observed_part", "law", "mode", "withholding"])
    if len(data) != 192 or not data.index.is_unique or not (data.sites == 37).all():
        raise ValueError("Missing paired scores")
    values = rows.loc[rows.law.isin([k for k, _ in LAWS]), "mean_difference"]
    lo, hi = min(0., values.min()), max(0., values.max())
    pad = max(.005, (hi-lo)*.055)
    xlim = lo-pad, hi+pad
    ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(*xlim)
    ticks = ticks[(ticks >= xlim[0]) & (ticks <= xlim[1])]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11.1))
    fig.subplots_adjust(left=.209, right=.976, top=.794, bottom=.128, hspace=.30, wspace=.085)
    for i, (panel, description) in enumerate(PANELS):
        for j, (part, title) in enumerate(REVEALS):
            ax = axes[i, j]
            ax.set_xlim(*xlim)
            ax.set_ylim(len(LAWS)-.5, -.5)
            for x in ticks:
                ax.axvline(x, color=TEXT if x == 0. else GRID, lw=1.1 if x == 0. else .6, zorder=0)
            for y in np.arange(len(LAWS)-1)+.5:
                ax.axhline(y, color=GRID, lw=.6, zorder=0)
            for y, (law, _) in enumerate(LAWS):
                for (mode, _, color), shift in zip(MODES, (-.29, 0., .29), strict=True):
                    pos = y+shift
                    x, z = [data.loc[(panel, part, law, mode, hold), "mean_difference"]
                            for hold in ("site", "connected")]
                    ax.plot([x, z], [pos-.04, pos+.04], color=color, lw=1., zorder=1)
                    ax.scatter(x, pos-.04, color="white", edgecolor=color, linewidth=1.2, s=35., zorder=2)
                    ax.scatter(z, pos+.04, marker="s", color=color, edgecolor="white",
                               linewidth=.5, s=22., zorder=3)
            ax.set_yticks(np.arange(len(LAWS)), [k for _, k in LAWS] if not j else [""]*len(LAWS))
            labels = ["0" if x == 0. else f"{x:+.3f}".replace("-", "−").rstrip("0") for x in ticks]
            ax.set_xticks(ticks, labels)
            ax.tick_params(axis="y", length=0., pad=11, labelsize=10.5, colors=TEXT)
            ax.tick_params(axis="x", length=0., pad=4, labelsize=9, colors=MUTED)
            if not i:
                ax.set_title(title, color=TEXT, fontsize=13, weight="bold", loc="left", pad=34)
            if not j:
                ax.text(0., 1.042, description, transform=ax.transAxes, weight="bold", size=10.5, color=MUTED)
            ax.spines[:].set_visible(False)
    fig.text(.032, .97, "Predicting total Pollena thickness from either component", size=18,
             weight="bold", color=TEXT, va="top")
    fig.text(.032, .927, "Mean Brier score minus the threshold score at 37 complete sections",
             size=12, color=TEXT, va="top")
    handles = [Line2D([], [], color=c, lw=2.4, label=label) for _, label, c in MODES]
    handles.extend([Line2D([], [], color=TEXT, marker="o", mfc="white", ms=6., linestyle="", label="One site held out"),
                    Line2D([], [], color=TEXT, marker="s", ms=5., linestyle="", label="Connected set held out")])
    fig.legend(handles=handles, bbox_to_anchor=(.022, .898), loc="upper left", ncol=5,
               frameon=False, labelcolor=TEXT, fontsize=10., columnspacing=1.5, handletextpad=.55)
    fig.text(.032, .076, "Negative differences favor the listed method. Each trial uses its own threshold reference.",
             color=TEXT, size=10.6, va="top")
    fig.text(.032, .045, "Ash receives the complementary share. A connected set links positions at most 100 m apart, including chains.",
             color=MUTED, size=9.8, va="top")
    fig.savefig(output, facecolor="white", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.input, args.output)
