"""Plot the 16-ray probabilities in the archived regional Gaussian mixtures."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


RISE, DOUBLE, TEXT, SHADE = "#006B6A", "#AD472A", "#192B3C", "#E9EDF1"
PAIRS = [(0., .1), (0., 1.), (1., 3.), (3., 10.)]


def plot(folder, path):
    index = pd.read_csv(folder/"context.csv").set_index("slug")
    local = pd.read_csv(folder/"local.csv")
    archived = local[(local.population == "archived") & (local.scale_km == 0.)].set_index("slug")
    # Sum two probabilities to avoid losing a small complement to rounding.
    limit = (archived.gradient+archived.minimum).sort_values(ascending=False, kind="stable")
    data = pd.read_csv(folder/"contrasts.csv.gz")
    rows = data[data.population == "archived"]
    if len(limit) != 29 or len(rows) != 870:
        raise ValueError("Require all 29 archived models")
    y = np.arange(len(limit))
    fig, axes = plt.subplots(1, 5, figsize=(13.8, 11.), gridspec_kw={"width_ratios": [.76, 1., 1., 1., 1.]})
    fig.subplots_adjust(left=.218, right=.982, top=.83, bottom=.089, wspace=.14)
    for k, ax in enumerate(axes):
        for v in (.0, .5, 1.):
            ax.axvline(v, color="#C9D2DB", linewidth=.7, zorder=1)
        ax.set_xlim(-.045, 1.045)
        ax.set_ylim(len(limit)-.5, -.5)
        ax.set_xticks([0., .5, 1.], ["0", "0.5", "1"])
        ax.set_yticks(y, limit.index if k == 0 else [])
        ax.tick_params(axis="both", length=0, colors=TEXT, labelsize=9.3, pad=6)
        ax.spines[:].set_visible(False)
        if k == 0:
            ax.scatter(limit, y, s=21, color=TEXT, zorder=3)
            ax.set_title("Limit as r → 0", color=TEXT, fontsize=11, weight="bold", pad=13)
            continue
        a, b = PAIRS[k-1]
        ax.set_title(f"{a:g} → {b:g} km", color=TEXT, fontsize=11, weight="bold", pad=13)
        for j, dist in enumerate(index.loc[limit.index].nearest_km):
            if dist > b:
                ax.axhspan(j-.5, j+.5, color=SHADE, lw=0., zorder=0)
        for factor, color, shift in ((1., RISE, -.145), (2., DOUBLE, .145)):
            selected = rows[(rows.inner_km == a) & (rows.outer_km == b) & (rows.factor == factor)]
            d = selected.set_index("slug").loc[limit.index]
            lo, hi = d.any_lower.to_numpy(), d.any_upper.to_numpy()
            ax.hlines(y+shift, lo, hi, color=color, lw=1.8, zorder=3)
            ax.scatter(np.r_[lo, hi], np.tile(y+shift, 2), s=9, color=color, linewidth=0., zorder=3)
    fig.text(.024, .965, "How often does the archived field thicken outward?", color=TEXT,
             size=18.5, weight="bold", va="top")
    fig.text(.024, .925, "Probability of exceeding the inner thickness on at least one of 16 fixed bearings",
             color=TEXT, size=12, va="top")
    handles = [Line2D([], [], color=TEXT, linestyle="", marker="o", ms=5, label="Any increase in the limit"),
               Line2D([], [], color=RISE, lw=2.4, marker="o", ms=3, label="Any increase"),
               Line2D([], [], color=DOUBLE, lw=2.4, marker="o", ms=3, label="More than double"),
               Patch(color=SHADE, label="Outer distance closer than every station")]
    fig.legend(handles=handles, bbox_to_anchor=(.016, .901), loc="upper left", ncol=4, frameon=False,
               labelcolor=TEXT, fontsize=10, columnspacing=2.)
    fig.text(.024, .042, "Each colored segment spans a lower and an upper bound. Narrow ranges appear as points.",
             fontsize=10.3, color=TEXT)
    fig.text(.024, .021, "Historical regional model only. Distances follow the authalic sphere. No crater dimensions are assumed.",
             fontsize=10.3, color=TEXT)
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    plot(args.input, args.output)
