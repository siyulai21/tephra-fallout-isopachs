"""Show the section-mean range separately from the looseness of tail bounds."""

from argparse import ArgumentParser
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from .calibration_kostenki_bounds import READINGS
from .calibration_receipts import require
from .calibration_runs import STUDY

INK, MUTED, MAIN, LIGHT = "#112b40", "#425c70", "#135f93", "#d4e6f0"
CUTOFF, ALT, RULE = "#b4471c", "#007b72", "#d8e0e5"


def read(folder):
    with (folder/"survival.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def chart(rows):
    require([float(r["thickness_cm"]) for r in rows] == list(READINGS), "Expected three fixed thresholds")

    def vector(field):
        x = np.array([float(r[field]) for r in rows])
        require(np.isfinite(x).all() and np.all((0. <= x) & (x <= 1.)), "Bad probability")
        return x

    lower = vector("minimum_survival")
    higher = vector("maximum_survival")
    one = vector("single")
    limit = vector("iid_limit")
    require(np.all(lower <= one) and np.all(one <= higher)
            and np.all(lower <= limit) and np.all(limit <= higher), "Benchmarks outside the envelope")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12., 5.9), gridspec_kw={"width_ratios": [1.22, 1.]})
    fig.subplots_adjust(left=.098, right=.947, bottom=.264, top=.706, wspace=.435)
    fig.text(.036, .924, "Kostenki 14   /   Arithmetic means at one location", fontsize=18.5,
             weight="bold", color=INK)
    fig.text(.036, .861, "The reported mean is 1.4 cm. The two other thresholds test rounding to the nearest 0.1 cm.",
             fontsize=11.2, color=MUTED)
    for a in (left, right):
        a.spines[["left", "right", "top"]].set_visible(False)
        a.spines["bottom"].set_color(RULE)
        a.set_axisbelow(True)
        a.grid(axis="x", color=RULE, linewidth=.8)
        a.tick_params(axis="both", labelsize=10., colors=INK, length=0., pad=7)
        a.xaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
        a.xaxis.set_major_formatter(PercentFormatter(1., decimals=1))
        a.axvline(.025, ls="--", color=CUTOFF, lw=1.5, zorder=1)
    left.set_title("Chance of exceeding each threshold", loc="left", fontsize=12.5,
                   color=INK, pad=14., weight="bold")
    y = [2., 1., 0.]
    left.hlines(y, lower, higher, color=LIGHT, lw=14., zorder=2)
    left.hlines(y, lower, higher, color=MUTED, lw=.9, zorder=2)
    for side in (lower, higher):
        left.vlines(side, np.array(y)-.105, np.array(y)+.105, color=MUTED, lw=1.3, zorder=3)
    left.scatter(one, np.array(y)+.064, color=MAIN, edgecolor="white", s=68., zorder=5)
    left.scatter(limit, np.array(y)-.064, marker="D", color=ALT, edgecolor="white", s=56., zorder=5)
    left.set_yticks(y, [f"{t:.2f} cm" for t in READINGS])
    left.get_yticklabels()[1].set_weight("bold")
    left.set_ylim(-.6, 2.6)
    left.set_xlim(0., 1.09*max(.025, max(higher)))
    left.legend(handles=[
        Line2D([0], [0], color=LIGHT, lw=8., label="Allowed averaging rules"),
        Line2D([0], [0], color=CUTOFF, lw=1.4, ls="--", label="2.5% cutoff"),
        Line2D([0], [0], ls="", marker="o", color=MAIN, markersize=8., label="One bed"),
        Line2D([0], [0], ls="", marker="D", color=ALT, markersize=7., label="Independent residual limit"),
    ], ncols=2, frameon=False, loc="upper left", bbox_to_anchor=(-.14, -.176),
        fontsize=9.7, labelcolor=INK, columnspacing=1.5)
    right.set_title("Upper bounds at 1.40 cm", loc="left", fontsize=12.5, color=INK, pad=14., weight="bold")
    values = [vector(k)[1] for k in ("markov_global", "markov_label", "markov_shared", "plus_right")]
    names = ["Global", "By component", "Shared field", "Jensen"]
    right.set_ylim(-.6, 3.6)
    right.set_xlim(0., 1.26*max(.025, max(values)))
    right.set_yticks([3., 2., 1., 0.], names)
    for i, x in enumerate(values):
        c = MAIN if i == 3 else MUTED
        right.hlines(3.-i, 0., x, color=c, lw=8., zorder=2)
        right.text(max(.025, x)+.018*right.get_xlim()[1], 3.-i, f"{np.ceil((x+1.e-9)*1.e5)/1.e5:.3%}", va="center", color=c, fontsize=10.,
                   weight="bold")
    right.text(-.02, -.235, "The first three use Markov’s inequality.\nAll four allow unknown dependence.\nPercentages are rounded up.",
               color=MUTED, transform=right.transAxes, va="top", fontsize=9.8, linespacing=1.34)
    fig.text(.036, .032, "The ranges reflect unknown averaging rules under the fitted model. They do not quantify preservation or site uncertainty.",
             color=MUTED, fontsize=9.8)
    return fig


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY/"kostenki")
    args = parser.parse_args()
    fig = chart(read(args.output))
    fig.savefig(args.output/"averages.png", dpi=175)
    plt.close(fig)
