"""Draw the two different effects of counting Mazama lower pumice."""
import argparse
from io import StringIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from .mazama_window import STUDY, inventory

INK, TEXT = "#183348", "#466174"
TEAL, ORANGE, MID = "#006e73", "#bd4b17", "#708491"
UP, DOWN = "#98375f", "#334e9d"
GRID = "#dae3e8"
TARGET = STUDY / "window.svg"


def draw(destination):
    directions = inventory.rows(STUDY / "directions.csv")
    altered = {r["section"] for r in directions}
    medians = inventory.rows(STUDY / "medians.csv")
    fixed = sorted((100*(float(r["pairs_cm"])/float(r["base_cm"])-1), r["site"])
                   for r in medians if r["site"] not in altered)
    y = np.array([v for v, k in fixed])
    if len(altered) != 97 or len(y) != 207 or (fixed[0][1], fixed[-1][1]) != (
            "S2003-MEDICINE", "B2024-UKR"):
        raise ValueError("Recheck plot annotations")
    with mpl.rc_context({"font.family": "DejaVu Sans", "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8da1ad", "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT, "svg.fonttype": "none",
                         "svg.hashsalt": "mazama-window-v1"}):
        fig = plt.figure(figsize=(13, 6.35), facecolor="white")
        fig.text(.043, .927, "Mazama   /   What changes if the lower pumice counts?",
                 weight="bold", size=20)
        fig.text(.044, .866, "At the sections, layer thicknesses add directly.  A spatial fit can change in either direction elsewhere.",
                 size=12, color=TEXT)
        left = fig.add_axes([.085, .23, .385, .475])
        right = fig.add_axes([.568, .23, .39, .475])
        for ax, title, subtitle in (
            (left, "A    Addition at 78 measured sections", "Lower pumice as a percentage of upper pumice"),
            (right, "B    Model response at 207 other sites", "Change in median thickness after 97 inputs increased"),
        ):
            ax.text(0, 1.188, title, transform=ax.transAxes, fontsize=13, weight="bold")
            ax.text(0, 1.082, subtitle, transform=ax.transAxes, fontsize=10, color=TEXT)
            ax.grid(axis="y", color=GRID, linewidth=.7)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=7, labelsize=9)
        for group, color, shape in (("NNE", TEAL, "o"), ("ESE", ORANGE, "^"), ("other", MID, "D")):
            use = [r for r in directions if r["status"] == "plain" and r["baseline"] == group]
            left.scatter([float(r["distance_km"]) for r in use], [float(r["extra_pct"]) for r in use],
                         c=color, marker=shape, s=48, edgecolors="white", linewidth=.7, zorder=3,
                         label=f"{group} ({len(use)})")
        left.set(xlim=(0, 130), ylim=(-8, 208), yticks=[0, 25, 50, 100, 150, 200])
        left.axhline(25, color=TEXT, ls=(0, (3, 3)), lw=.95)
        left.set_xlabel("Distance from reference vent (km)", labelpad=8)
        left.legend(frameon=False, loc="upper right", fontsize=9, handletextpad=.3)
        right.axhspan(-10, 10, color="#eaf0f3", zorder=0)
        right.axhline(0, color="#8da1ad", lw=.9)
        rank = np.arange(1, len(y)+1)
        for mask, color in ((abs(y) < 10, MID), (y <= -10, DOWN), (y >= 10, UP)):
            right.scatter(rank[mask], y[mask], color=color, s=12, edgecolors="none")
        right.set(ylim=(-32, 47), xlim=(-3, 212), xticks=[1, 50, 100, 150, 207],
                  yticks=[-30, -20, -10, 0, 10, 20, 30, 40])
        right.set_xlabel("Site rank by change in median thickness", labelpad=8)
        right.annotate(f"Upper Kirk Road  +{y[-1]:.1f}%", (207, y[-1]), xytext=(-12, 3),
                       ha="right", textcoords="offset points", color=UP, weight="bold", size=10)
        right.annotate(f"Medicine Lake  −{abs(y[0]):.1f}%", (1, y[0]), xytext=(12, -3),
                       textcoords="offset points", color=DOWN, weight="bold", size=10)
        right.text(9, 33, f"{sum(y>=10)} increases of 10% or more", color=UP, size=10)
        right.text(9, 23, f"{sum(y<=-10)} decreases of 10% or more", color=DOWN, size=10)
        fig.text(.043, .083, "A    Young (1990), two positive readings per section.  The dashed line marks a 25% addition.  Bearings describe locations only.",
                 color=TEXT, size=9.7)
        fig.text(.043, .038, "B    The stress test also includes 19 pairs with minima.  The other sites keep their original inputs.  Timing and total volume remain unresolved.",
                 color=TEXT, size=9.7)
        buffer = StringIO()
        fig.savefig(buffer, format="svg", metadata={"Date": None, "Title": "Mazama event-window sensitivity"})
        plt.close(fig)
    svg = "\n".join(line.rstrip() for line in buffer.getvalue().splitlines()) + "\n"
    if destination:
        destination.write_text(svg, encoding="utf-8")
    elif svg.encode() != TARGET.read_bytes():
        raise ValueError("Different Mazama diagram")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    draw(parser.parse_args().output)
