"""Equal reports can hide angular variation. Show the 48 verified design comparisons."""

import argparse
from csv import DictReader
from fractions import Fraction as Q
import json
from math import pi
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from .calibration_bearings import roster
from .calibration_bearings_driver import ARCHIVE, STUDY, digest
from .calibration_tangent import check


INK = "#102F43"
MUTED = "#455C6B"
SCHEMES = [(6, "#00756C", "o"), (8, "#BD4F1F", "s"), (12, "#665398", "^")]
K = [0, 1, 3, 6]


def inventory(rows):
    designs = roster()
    result = {}
    for r in rows:
        key = r["key"]
        check(key in designs, "Unknown angular design")
        design = designs[key]
        s = design.survey
        address = (len(s.radii), design.slope, s.longest, s.absolute)
        check(address not in result and r["target"] in ("True", "False"), "Invalid angular result")
        if r["target"] == "True":
            lo, hi = Q(r["factor_lower"]), Q(r["factor_upper"])
            check(1 <= lo <= hi <= lo*Q("1.0001"), "Missing numerical precision")
            result[address] = float(hi)
        else:
            result[address] = np.nan
    check(len(result) == len(designs), "Incomplete angular comparison")
    return result


def example(degrees, *, slope=3, count=8):
    """Two continuous log-Lipschitz profiles, sharing all eight 1 cm site readings."""
    half_gap = pi/count
    d = np.abs((np.radians(degrees)+half_gap) % (2*half_gap)-half_gap)
    return np.exp(-slope*d), np.exp(slope*d)


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE5E8", lw=.8)
    ax.tick_params(axis="both", colors=MUTED, length=2, pad=4, labelsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#ABBDC6")


def illustrate(ax):
    style(ax)
    degrees = np.linspace(0., 90., 801)
    low, high = example(degrees)
    ax.fill_between(degrees, low, high, color="#E4F0F2")
    ax.plot(degrees, high, lw=2., color=INK)
    ax.plot(degrees, low, lw=2., color=INK)
    ax.scatter([0., 45., 90.], [1.]*3, s=47, color="white", edgecolor=INK, lw=1.7, zorder=4)
    x = pi*3/8
    for mean in (np.expm1(x)/x, -np.expm1(-x)/x):
        ax.axhline(mean, ls=(0, (4, 4)), color="#8B4809", lw=1.3)
        ax.text(45., mean+(.19 if mean > 1. else -.19), f"{mean:.2f} cm", ha="center",
                va="center", color="#8B4809", fontsize=10.5, weight="bold")
    ax.text(45., 1.40, "1 cm", color=INK, fontsize=10., ha="center", va="center")
    ax.set(xlim=(-3., 93.), ylim=(0., 3.6), xticks=[0., 22.5, 45., 67.5, 90.])
    ax.set_xlabel("Bearing (degrees)", color=MUTED, labelpad=8)
    ax.set_ylabel("Thickness (cm)", color=MUTED, labelpad=7)
    ax.set_title("Two gaps on one circle", loc="left", fontsize=12.5, weight="bold", color=INK, pad=12)


def draw(results):
    fig = plt.figure(figsize=(13.8, 7.5), facecolor="white")
    grid = fig.add_gridspec(2, 3, left=.063, right=.973, bottom=.247, top=.746,
                            width_ratios=[1.16, 1., 1.], wspace=.33, hspace=.51)
    fig.text(.026, .938, "How should 96 sites be divided between rings and bearings?",
             fontsize=19, weight="bold", color=INK)
    fig.text(.026, .88, "Equal spacing around each ring  ·  5% relative tolerance  ·  "
             "Minimum volume 25 km³  ·  Smaller error factors are better", fontsize=11.8, color=MUTED)
    illustrate(fig.add_subplot(grid[:, 0]))
    fig.text(.063, .162, "Eight bearings, angular bound K = 3.", fontsize=10., color=MUTED)
    fig.text(.063, .13, "Dashed lines show full-circle means.", fontsize=10., color=MUTED)
    handles = [Line2D([], [], color=color, marker=marker, lw=1.8, markersize=6.,
                      label=f"{n} rings × {96//n} sites") for n, color, marker in SCHEMES]
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(.693, .855),
               labelcolor=INK, ncol=3, fontsize=10.5, columnspacing=2.1)
    for i, absolute in enumerate((Q(0), Q(".005"))):
        for j, length in enumerate((300, 10000)):
            ax = fig.add_subplot(grid[i, j+1])
            style(ax)
            ax.set_title(f"L ≤ {length:,} km   ·   " + ("a = 0.005 cm" if absolute else "a = 0"),
                         loc="left", weight="bold", color=INK, fontsize=11, pad=7)
            for n, color, marker in SCHEMES:
                values = [results[n, k, length, absolute] for k in K]
                ax.plot(K, values, lw=1.6, color=color, marker=marker, ms=5.5)
            ax.set(xlim=(-.25, 6.25), xticks=K)
            ymax = max([1.1]+[v for key, v in results.items() if key[2] == length and np.isfinite(v)])
            ax.set_ylim(.95, ymax*1.04)
            ax.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
            ax.set_ylabel("Error factor", color=MUTED, labelpad=5)
            if i:
                ax.set_xlabel("Angular bound K (per radian)", color=MUTED, labelpad=7)
    fig.text(.026, .072, "L limits the exponential thinning length. The absolute tolerance a adds to "
             "the relative error allowance at every site.", color=INK, fontsize=10.4)
    fig.text(.026, .032, "Lines connect checked upper factors at the four tested values of K. "
             "The vertical range differs between columns.", color=MUTED, fontsize=10.4)
    return fig


def plot(output):
    signature = json.loads((output/"receipt.json").read_text())
    for name in ("conditions.csv", ARCHIVE):
        check(digest(output/name) == signature["files"][name], "Changed angular archive")
    with (output/"conditions.csv").open() as handle:
        cases = inventory(DictReader(handle))
    fig = draw(cases)
    fig.savefig(output/"bearings.png", dpi=156)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY/"bearings")
    plot(parser.parse_args().output)
