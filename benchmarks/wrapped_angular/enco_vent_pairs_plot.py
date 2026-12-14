"""Compare the original and pairwise 16-bearing probability enclosures."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .enco_vent_pairs_study import PRIOR
from .enco_vent_plot import DOUBLE, PAIRS, RISE, SHADE, TEXT


MARGINAL = "#9FAFBE"


def plot(folder, path):
    context = pd.read_csv(PRIOR/"context.csv").set_index("slug")
    local = pd.read_csv(PRIOR/"local.csv")
    field = local[(local.population == "archived") & (local.scale_km == 0.)].set_index("slug")
    index = (field.gradient+field.minimum).sort_values(ascending=False, kind="stable").index
    table = pd.read_csv(folder/"unions.csv")
    if (len(index) != 29 or len(table) != 232 or set(index) != set(table.slug)
            or table.duplicated(["slug", "inner_km", "outer_km", "factor"]).any()):
        raise ValueError("The figure requires all 29 historical mixtures and 232 bounds")
    y = np.arange(29)
    fig, axes = plt.subplots(1, 4, figsize=(13.3, 11.))
    fig.subplots_adjust(left=.216, right=.983, bottom=.089, top=.835, wspace=.12)
    for j, (ax, (a, b)) in enumerate(zip(axes, PAIRS, strict=True)):
        ax.set_title(f"{a:g} → {b:g} km", color=TEXT, fontsize=12, weight="bold", pad=11)
        ax.set_xlim(-.033, 1.033)
        ax.set_ylim(len(y)-.5, -.5)
        ax.set_xticks([0., .25, .5, .75, 1.], ["0", ".25", ".50", ".75", "1"])
        ax.set_yticks(y, index if j == 0 else [])
        ax.tick_params(axis="both", length=0, colors=TEXT, labelsize=9.5, pad=6)
        ax.spines[:].set_visible(False)
        for x in (0., .25, .5, .75, 1.):
            ax.axvline(x, color="#9CABB9" if x == .5 else "#D4DCE3", lw=1.1 if x == .5 else .6,
                       linestyle="--" if x == .5 else "-", zorder=1)
        for i, nearest in enumerate(context.loc[index].nearest_km):
            if nearest > b:
                ax.axhspan(i-.5, i+.5, color=SHADE, lw=0., zorder=0)
        for factor, color, shift in ((1., RISE, -.16), (2., DOUBLE, .16)):
            d = table[(table.inner_km == a) & (table.outer_km == b) & (table.factor == factor)]
            r = d.set_index("slug").loc[index]
            if (r.marginal_width+1.e-8 < r.full_width).any():
                raise ArithmeticError("A pairwise interval is wider than the marginal one")
            position = y+shift
            ax.hlines(position, r.marginal_lower, r.marginal_upper, color=MARGINAL, lw=4., zorder=2)
            ax.hlines(position, r.pair_lower, r.tree_upper, color=color, lw=2.2, zorder=3)
            ax.scatter(np.r_[r.pair_lower, r.tree_upper], np.tile(position, 2), s=10.,
                       linewidth=0., color=color, zorder=4)
    fig.text(.024, .96, "How much do paired bearings narrow the probability bounds?",
             color=TEXT, fontsize=17.5, weight="bold", va="top")
    fig.text(.024, .921, "Outward thickening on at least one of 16 rays in the archived regional field",
             color=TEXT, fontsize=12, va="top")
    handles = [Line2D([], [], color=MARGINAL, lw=4., label="Original marginal bounds"),
               Line2D([], [], color=RISE, lw=2.4, marker="o", ms=3, label="Any increase"),
               Line2D([], [], color=DOUBLE, lw=2.4, marker="o", ms=3, label="More than double"),
               Patch(color=SHADE, label="Outer distance closer than every station")]
    fig.legend(handles=handles, bbox_to_anchor=(.016, .9), loc="upper left", ncol=4, frameon=False,
               labelcolor=TEXT, fontsize=10, columnspacing=2.)
    fig.text(.024, .042, "Each colored segment spans the new lower and upper bounds. Narrow intervals appear as points.",
             color=TEXT, fontsize=10.2)
    fig.text(.024, .021, "The dashed line marks probability 0.5. Distances follow the authalic sphere. No crater radius is assumed.",
             color=TEXT, fontsize=10.2)
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    plot(args.input, args.output)
