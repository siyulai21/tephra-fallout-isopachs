"""Display a fixed-total contrast and its implications for intervals in different surveys."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .calibration_design import EARTH, FIELDS, METRIC, SEEDS, layout
from .calibration_identifiability import alternative

INK, FAINT, BLUE, OCHRE = "#213345", "#d5dee2", "#086a78", "#b35327"


def curves(ax):
    core, broad = FIELDS["diffuse"]
    radius = np.geomspace(5., EARTH.rho_max, 1000)
    for pulse, color in ((broad, BLUE), (alternative(2.), OCHRE)):
        cumulative = core.volume*core.fraction(radius)+pulse.volume*pulse.fraction(radius)
        ax.plot(radius, cumulative, lw=2.5, color=color)
        level = cumulative[-1]+3. if color == OCHRE else 31.
        ax.text(radius[-1], level, f"{cumulative[-1]:.2f} km³", color=color,
                ha="right", fontsize=10, weight="bold")
    for name, label, dx, ha in (("truncated", "Six rings", .78, "right"),
                                 ("inspected", "Eight rings", 1.28, "left")):
        last = []
        for seed in SEEDS:
            _, xy, _, masks, _ = layout(seed)
            keep = masks.get(name, np.ones(len(xy), bool))
            last.append(np.linalg.norm(xy[keep]*METRIC, axis=1).max())
        ax.axvspan(min(last), max(last), color=FAINT, zorder=-3)
        ax.text(dx*np.mean(last), 87, label, ha=ha, fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_xticks([10., 100., 1000., 10000.], ["10", "100", "1,000", "10,000"])
    ax.set(xlim=(5., 14700.), ylim=(0., 140.), yticks=[0, 30, 60, 90, 120],
           xlabel="Equal-area radius (km)", ylabel="Volume inside radius (km³)")
    ax.set_title("Most of the difference lies far afield", loc="left", weight="bold", fontsize=11, pad=13)
    ax.grid(axis="y", color=FAINT, lw=.65)
    ax.set_axisbelow(True)


def intervals(ax, table):
    designs = [
        ("uncensored", "Uncensored (96)"), ("inspected", "Inspected (96)"),
        ("random", "Random gaps (72)"), ("sector", "Sector gap (72)"), ("truncated", "Six rings (72)"),
    ]
    for y, (arm, _) in enumerate(designs):
        values = table.loc[(table.factor == 2.) & (table.arm == arm) & (table.method == "refined")]
        values = values.set_index("layout").loc[list(SEEDS), "both_covered_probability"].to_numpy()
        ax.scatter(values, y+np.array([-.15, 0., .15]), s=23, facecolor=INK, edgecolor="white", lw=.6, zorder=3)
        x, ha = (values.min()-.04, "right") if values.min() > .65 else (values.max()+.04, "left")
        ax.text(x, y, f"{100.*values.min():.1f}–{100.*values.max():.1f}%",
                va="center", ha=ha, color=INK, fontsize=9)
    ax.set_yticks(range(len(designs)), [name for _, name in designs])
    ax.set(xlim=(0., 1.), ylim=(len(designs)-.5, -.5),
           xlabel="Lower bound on probability of covering both totals")
    ax.set_xticks(np.arange(0., 1.01, .2))
    ax.xaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    ax.grid(axis="x", color=FAINT, lw=.65)
    ax.set_axisbelow(True)
    ax.set_title("What 95% coverage would require", loc="left", weight="bold", fontsize=11, pad=13)


def draw(output):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.titlecolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "font.size": 9})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.2))
    fig.subplots_adjust(left=.067, right=.98, wspace=.41, bottom=.25, top=.85)
    curves(left)
    intervals(right, pd.read_csv(output / "bounds.csv"))
    fig.text(.067, .045, "Shading shows the outermost radius across three layouts. Dots show the bound in each "
             "layout for 50.00 versus 121.31 km³.", fontsize=9, color=INK)
    fig.savefig(output / "diffuse-limits.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
