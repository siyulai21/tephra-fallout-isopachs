"""Display all 29 angular medians per target without pooling observations or bearings."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd


TEXT, GRAY, GRID = "#1C3042", "#506876", "#D8E1E7"
SERIES = (("min_log_width", "All-label minimum", "#006B6A", -.165),
          ("stored_log_width", "Stored mixture minimum", "#AD472A", .165))


def plot(folder, output):
    data = pd.read_csv(folder/"bearings.csv")
    summary = pd.read_csv(folder/"summary.csv")
    key = ["kind", "inner_km", "outer_km"]
    if (len(data) != 493 or len(summary) != 17 or data.duplicated(key+["slug"]).any()
            or summary.duplicated(key).any() or data.slug.nunique() != 29):
        raise ValueError("The precision plot requires 29 surveys and all 17 angular targets")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 7.6))
    fig.subplots_adjust(left=.088, right=.925, bottom=.21, top=.79, wspace=.48)
    for ax, kind, heading in zip(axes, ("ring", "ratio"),
                                  ("Thickness at one distance", "Outer to inner thickness ratio"), strict=True):
        sub = data[data.kind == kind]
        table = summary[summary.kind == kind].sort_values(["outer_km", "inner_km"])
        labels = []
        for i, r in enumerate(table.itertuples()):
            values = sub[(sub.inner_km == r.inner_km) & (sub.outer_km == r.outer_km)]
            if len(values) != 29 or (values.outer_span == "inside").sum() != r.within_span:
                raise ValueError("Unmatched reporting distance or radial span")
            labels.append(f"{r.outer_km:g}" if kind == "ring" else f"{r.inner_km:g} → {r.outer_km:g}")
            if i % 2 == 0:
                ax.axhspan(i-.5, i+.5, facecolor="#F1F5F7", lw=0., zorder=0)
            for column, _, color, shift in SERIES:
                width = values[column+"_median"].to_numpy()
                if np.any(width <= 0.) or not np.isfinite(width).all():
                    raise ValueError("A log axis requires all observed interval widths to be positive")
                lo, p, hi = np.quantile(width, [.25, .5, .75])
                np.testing.assert_allclose(p, getattr(r, column+"_median"), rtol=1.e-12)
                y = i+shift
                ax.scatter(width, np.full_like(width, y), color=color, marker="o", alpha=.36,
                           s=11., linewidth=0., zorder=2)
                ax.plot([lo, hi], [y, y], color=color, lw=2.6, zorder=3)
                ax.scatter([p], [y], color=color, marker="D", edgecolors="white", linewidth=.7, s=36., zorder=4)
            ax.text(1.032, i, str(r.within_span), va="center", ha="center", transform=ax.get_yaxis_transform(),
                    color=GRAY, fontsize=10.)
        ax.set_title(heading, loc="left", fontsize=12.4, weight="bold", color=TEXT, pad=12.)
        ax.set_yticks(np.arange(len(labels)), labels)
        ax.set_ylim(len(labels)-.5, -.5)
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Minimum 95% interval width in natural log units", labelpad=8., color=TEXT)
        ax.grid(axis="x", color=GRID, lw=.8, zorder=1)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", colors=TEXT, labelsize=10., length=0., pad=6.)
        ax.text(1.032, 1.025, "n", ha="center", va="bottom", transform=ax.transAxes,
                color=GRAY, weight="bold", fontsize=10.)
    fig.text(.032, .962, "How much posterior uncertainty remains at different distances?",
             color=TEXT, fontsize=17., weight="bold", va="top")
    fig.text(.032, .915, "Each dot is the median lower bound over 16 bearings for one historical survey. Distances are in km.",
             color=TEXT, fontsize=11.5, va="top")
    handles = [Line2D([], [], color=color, marker="D", linewidth=2.8, label=label)
               for _, label, color, _ in SERIES]
    fig.legend(handles=handles, bbox_to_anchor=(.024, .115), loc="upper left", frameon=False,
               ncol=2, fontsize=10.5, labelcolor=TEXT, columnspacing=2.)
    fig.text(.032, .054, "Diamonds show the median and segments span the middle half of the 29 survey medians. A width of 0.693 gives roughly a twofold interval.",
             color=GRAY, fontsize=9.7)
    fig.text(.032, .026, "n counts surveys whose observed distances span the outer radius. The two horizontal axes have different logarithmic ranges.",
             color=GRAY, fontsize=9.7)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.input, args.output)
