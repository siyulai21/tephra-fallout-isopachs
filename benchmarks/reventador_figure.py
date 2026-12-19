"""Draw the field, thickness–area and outer holdout contrasts for El Reventador."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmarks.reventador import AUDIT
from benchmarks.reventador_comparison import PAPER, LEVELS

INK, GREEN, RUST, SUB = "#163444", "#00796e", "#b04322", "#4b6273"


def style(ax, title):
    ax.set_title(title, loc="left", color=INK, size=13, weight="bold", pad=16)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#becfd4")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, colors=SUB)


def plot(path):
    fits = pd.read_csv(AUDIT/"sensitivity.csv").set_index("run")
    laws = pd.read_csv(AUDIT/"laws.csv").set_index("run")
    outer = pd.read_csv(AUDIT/"outer-sites.csv").merge(pd.read_csv(AUDIT/"forecasts.csv"),
                                                       on="row_id", validate="one_to_one")
    points = outer[outer.kind_x == "measured"].sort_values("direct_signed_error")
    with plt.rc_context({"font.size": 10, "axes.labelcolor": SUB, "text.color": INK}):
        fig = plt.figure(figsize=(12, 8.3))
        grid = fig.add_gridspec(2, 2, left=.08, right=.95, top=.81, bottom=.13,
                                height_ratios=[1, .92], hspace=.67, wspace=.33)
        fig.text(.035, .944, "What changes the volume of El Reventador ash?", weight="bold", size=21)
        fig.text(.035, .897, "3 November 2002   /   Ecuador      •      Field measurements and matched model comparisons",
                 size=12, color=SUB)
        ax = fig.add_subplot(grid[0, 0])
        style(ax, "A    Bulk fallout by survey choice")
        for offset, suffix, color, name in ((.15, "", GREEN, "67 sites"), (-.15, "-west", RUST, "Without S1–3")):
            y = np.array([2, 1, 0])+offset
            v = np.array([fits.loc[k+suffix, "km3"]*1000 for k in ("loose", "raw", "rain")])
            ax.barh(y, v, color=color, height=.235, label=name)
            for a, b in zip(y, v):
                ax.text(b+3, a, f"{b:.1f}", va="center", weight="bold", color=color)
        ax.set(yticks=[2, 1, 0], yticklabels=["Loose", "Observed", "Rain"], xlim=(0, 174),
               ylim=(-.44, 3.02), xlabel="Integrated median map  (million m³)")
        ax.legend(loc="upper left", bbox_to_anchor=(-.02, 1.08), ncol=2, frameon=False)
        ax.grid(axis="x", color="#e0e7e9")
        ax = fig.add_subplot(grid[0, 1])
        style(ax, "B    Same four rain-compacted levels")
        x = np.linspace(0, 72, 150)
        for name, source, areas, color in (
            ("rain", "Fitted map", [fits.loc["rain", f"area_{q}_km2"] for q in LEVELS], GREEN),
            ("Table 3", "Published areas", PAPER, RUST),
        ):
            law = laws.loc[name]
            ax.semilogy(x, law.intercept_mm*np.exp(-law.slope_per_km*x), color=color, lw=1.5, ls="--")
            ax.scatter(np.sqrt(areas), 10*np.array(LEVELS), label=source, c=color, s=50, zorder=4)
        ax.set(xlabel="Square root of area  (km)", ylabel="Thickness  (mm)", xlim=(0, 73), ylim=(.9, 145))
        ax.set_yticks([1, 3, 10, 20, 40, 100], ["1", "3", "10", "20", "40", "100"])
        ax.minorticks_off()
        ax.legend(loc="upper right", frameon=False)
        ax.grid(axis="y", color="#e0e7e9")
        ax = fig.add_subplot(grid[1, :])
        style(ax, "C    The outer 14 measured beds, predicted from the 51 inner sites")
        x = np.arange(len(points))
        d, e = np.exp(points.direct_signed_error), np.exp(points.exponential_signed_error)
        ax.axhline(1, color=SUB, ls=":", lw=1.5)
        ax.vlines(x, e, d, color=SUB, lw=1.4)
        ax.scatter(x, d, label="Direct median", color=GREEN, s=82, zorder=3)
        ax.scatter(x, e, label="Exponential continuation", marker="D", facecolor="white", edgecolor=RUST,
                   linewidth=1.7, s=32, zorder=4)
        ax.legend(loc="upper left", ncol=2, frameon=False)
        ax.set(xticks=x, xticklabels=points.id, ylim=(.65, 7.4), yticks=[1, 2, 3, 4, 5, 6, 7],
               ylabel="Predicted ÷ measured", xlabel="Station, ordered by direct overprediction")
        ax.grid(axis="y", color="#e0e7e9")
        fig.text(.035, .029, "A–B   Le Pennec et al. (2026), Appendix A1 and Table 3. Dashed lines fit log thickness.     "
                 "C   Exploratory distal test. A ratio of 1 is exact.", size=9.5, color=SUB)
        fig.savefig(path, dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
