"""Visualize integration brackets for the upper bound, without implying attainability."""

from argparse import ArgumentParser
import csv
import json
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from .calibration_kostenki_plot import CUTOFF, INK, MAIN, MUTED, RULE
from .calibration_receipts import require
from .calibration_runs import digest

DESIGNS = ((1.35, .23, "#80528d", "o", "1.35 cm"), (1.4, 0., MAIN, "s", "1.40 cm  (reported)"),
           (1.45, -.23, "#007566", "D", "1.45 cm"))
SIZES = (0, 10, 100, 1000)


def read(folder):
    path = folder/"survival.csv"
    require(digest(path) == json.loads((folder/"receipt.json").read_text())["files"][path.name],
            "Changed spatial comparison")
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def chart(rows):
    roster = [(float(row["thickness_cm"]), int(row["radius_m"])) for row in rows]
    require(roster == [(t, r) for t, *_ in DESIGNS for r in SIZES], "Changed threshold or position")
    fig, ax = plt.subplots(figsize=(11.6, 6.35))
    fig.subplots_adjust(left=.165, right=.951, bottom=.187, top=.719)
    fig.text(.034, .931, "Kostenki 14   /   How far can the sections be from the register point?",
             fontsize=17., color=INK, weight="bold")
    fig.text(.034, .867, "Upper bounds on the probability that a weighted arithmetic mean reaches each thickness",
             fontsize=11.5, color=MUTED)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(length=0., labelsize=10., colors=INK, pad=8.)
    ax.set_axisbelow(True)
    ax.set_xlim(.0215, .02586)
    ax.set_xticks(np.arange(.022, .0256, .0005))
    ax.xaxis.set_major_formatter(PercentFormatter(1., decimals=2))
    ax.grid(axis="x", color=RULE, linewidth=.8)
    ax.set_ylim(-.46, 3.46)
    ax.set_yticks([3., 2., 1., 0.], ["Same position", "Within 10 m", "Within 100 m", "Within 1 km"])
    ax.axvline(.025, ls="--", lw=1.6, color=CUTOFF)
    for y in (.5, 1.5, 2.5):
        ax.axhline(y, lw=.75, color=RULE)
    legend = []
    for (t, offset, color, marker, label), group in zip(DESIGNS, np.array(rows).reshape(3, 4), strict=True):
        legend.append(Line2D([0], [0], color=color, marker=marker, lw=2., markersize=6., label=label))
        for i, row in enumerate(group):
            low = float(row["plus_left"])-1.e-9
            high = float(row["maximum_survival"])
            require(.0215 < low <= high < .0253 and abs(float(row["plus_right"])+1.e-9-high) < 1.e-13,
                    "Unexpected grid bracket")
            y = 3.-i+offset
            ax.hlines(y, low, high, lw=2.7, color=color)
            ax.vlines(low, y-.045, y+.045, lw=1.6, color=color)
            ax.scatter(high, y, color=color, marker=marker, s=28., zorder=3)
            ax.text(high+.000071, y, f"{ceil(high*1.e5)/1.e5:.3%}", color=color,
                    va="center", fontsize=9.4, weight="bold" if t == 1.4 else "normal")
    legend.append(Line2D([0], [0], color=CUTOFF, lw=1.6, ls="--", label="2.5% cutoff"))
    fig.legend(handles=legend, ncols=4, frameon=False, loc="center left",
               bbox_to_anchor=(.153, .781), fontsize=10.5, labelcolor=INK, columnspacing=2.6)
    fig.text(.034, .073, "Each line spans the integration bracket for an upper bound. Labels round its upper end up.",
             color=MUTED, fontsize=10.)
    fig.text(.034, .031, "At 1.35 cm the 1 km bound leaves the comparison open. A reversal has not been demonstrated.",
             color=INK, fontsize=10.1)
    return fig


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    folder = parser.parse_args().output
    figure = chart(read(folder))
    figure.savefig(folder/"spacing.png", dpi=180)
    plt.close(figure)
