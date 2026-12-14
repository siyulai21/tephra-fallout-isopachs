"""Draw the pre-inclusion prediction check from verified tables."""
import argparse
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from benchmarks import andes_chaiten_challenge as study


def figure(folder=study.OUT):
    study.verify(folder)
    named = pd.read_csv(folder / "named.csv").set_index("site")
    regions = pd.read_csv(folder / "regional.csv")
    points = pd.read_csv(folder / "block-points.csv.gz")
    village = named.loc["village"]
    out = BytesIO()
    ink, sky, pale, alert, muted = "#142D47", "#177979", "#80C7BF", "#B44824", "#526B80"
    style = {"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
             "xtick.color": muted, "ytick.color": ink, "axes.labelcolor": ink,
             "axes.edgecolor": "#97AAB7", "axes.spines.top": False, "axes.spines.right": False}
    with mpl.rc_context(style):
        fig = Figure(figsize=(11.0, 5.35), dpi=160)
        FigureCanvasAgg(fig)
        fig.text(.025, .929, "Chumildén before adding the coastal observation", weight="bold", fontsize=16)
        fig.text(.025, .873, "Chaitén 2008    /    328 locations    /    Exploratory comparison to an estimated 2 mm by 2 June",
                 color=muted, fontsize=10)
        fig.text(.025, .779, "A   Predicted thickness at a new bed", weight="bold", fontsize=11)
        fig.text(.56, .779, "B   Errors in two spatial holdout designs", weight="bold", fontsize=11)

        ax = fig.add_axes([.184, .258, .286, .467])
        ax.set_xscale("log")
        ax.set_xlim(.0004, 5.)
        ax.set_ylim(-.42, 4.63)
        ax.set_xticks([.001, .01, .1, 1., 2.], ["0.001", "0.01", "0.1", "1", "2"])
        ax.minorticks_off()
        ax.set_yticks([4, 3, 2, 1, 0],
                      ["Settlement", "Locality label", "Census entity", "Whole locality", "Land within 5 km"])
        ax.tick_params(axis="y", length=0, pad=11)
        ax.grid(axis="x", lw=.65, color="#D9E3E8", zorder=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Thickness (mm, logarithmic scale)", labelpad=8)
        ax.axvline(2., color=alert, lw=1.7)
        for key, i in (("village", 4), ("locality", 3)):
            row = named.loc[key]
            ax.plot([row.bed_q025_mm, row.bed_q975_mm], [i, i], color=sky, lw=2, zorder=3)
            ax.scatter(row.bed_median_mm, i, color=sky, s=42, zorder=4)
        ax.axhline(2.5, color="#D9E3E8", lw=1.1)
        for key, i in (("entity", 2), ("locality", 1), ("land5", 0)):
            row = regions[(regions.spacing_m == 250) & (regions.field == "bed") & (regions.region == key)].iloc[0]
            ax.plot([row.min_q025_mm, row.max_q975_mm], [i, i], color=sky, lw=1.8, zorder=3)
            ax.plot([row.min_median_mm, row.max_median_mm], [i, i], color=sky,
                    lw=6, zorder=4, solid_capstyle="round")
        ax.text(1.52, 2.0, "Reported", color=alert, ha="right", va="center", rotation=90, fontsize=9)

        ax = fig.add_axes([.614, .258, .352, .467])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(.012, 460)
        ax.set_ylim(.00000027, 2.5)
        ax.set_xticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        ax.set_yticks([1.e-6, 1.e-4, 1.e-2, 1])
        ax.set_ylabel("Upper-tail probability", labelpad=5)
        ax.set_xlabel("Reported / predicted bed median", labelpad=8)
        ax.minorticks_off()
        ax.grid(color="#D9E3E8", lw=.6)
        ax.axhline(.025, lw=.85, color=muted, ls="--")
        ax.axhline(village.bed_p_ge_2, lw=.9, color=alert, ls=":")
        for key, marker, colour, title in (("geographic", "o", sky, "Geographic"),
                                           ("quadrants", "^", "#46678C", "Quadrant")):
            sub = points[points.design == key]
            ax.scatter(sub.ratio_bed, sub.upper_tail, s=13, marker=marker, color=colour, linewidth=0,
                       label=title, alpha=.75, zorder=3)
        ax.scatter(2/village.bed_median_mm, village.bed_p_ge_2,
                   marker="*", s=195, color=alert, zorder=6, linewidth=1, edgecolor="white")
        ax.annotate("Chumildén", (2/village.bed_median_mm, village.bed_p_ge_2), (.92, 2.5e-6),
                    xycoords="data", color=alert, weight="bold", ha="right", fontsize=9,
                    textcoords=("axes fraction", "data"), arrowprops=dict(arrowstyle="-", lw=.85, color=alert))
        ax.text(.018, .019, "0.025", fontsize=8, color=muted, va="top")
        ax.legend(frameon=False, loc="lower left", fontsize=9, handletextpad=.2, borderpad=.12,
                  markerscale=1.4)
        fig.text(.026, .093, "Thin lines span pointwise central 95% intervals.",
                 fontsize=9, color=muted)
        fig.text(.026, .051, "Dots give medians. Thick lines span medians on the 250 m grid.",
                 fontsize=9, color=muted)
        fig.text(.533, .093, "Each design holds out the same 275 point estimates in blocks.",
                 fontsize=9, color=muted)
        fig.text(.533, .051, "The star uses the earlier all-site fit. Errors cluster by sector.",
                 fontsize=9, color=muted)
        fig.savefig(out, format="png", dpi=160, metadata={"Software": "tephra-fallout-isopachs"})
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=study.OUT / "comparison.png")
    args = parser.parse_args()
    args.output.write_bytes(figure())
