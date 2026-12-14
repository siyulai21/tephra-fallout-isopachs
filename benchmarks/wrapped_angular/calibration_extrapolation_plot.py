"""Plot interval misses and bias outside training support for the fixed holdouts."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .calibration_plot import INK, LABELS, OCHRE, TEAL


def frame(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=INK, length=0, pad=5, labelsize=9.5)
    ax.grid(axis="x", color="#e3e8ea", linewidth=.8)
    ax.set_axisbelow(True)


def plot(folder):
    data = pd.read_csv(folder / "sites.csv")
    radial = data.loc[data.stratum == "radial"]
    case = radial.groupby("eruption").agg(
        count=("row_id", "size"), bias=("log_ratio", "mean"),
        below=("below_lower", "sum"), above=("above_upper", "sum")
    ).sort_values("bias", ascending=True)
    fig = plt.figure(figsize=(11.4, 12.2))
    fig.text(.035, .954, "Where geographic forecasts miss measured beds", color=INK, size=20, weight="bold")
    fig.text(.035, .923, f"{len(data):,} test measurements in {data.eruption.nunique()} eruptions. "
             "Each forecast uses only sites retained in its own training fold.", color=INK, size=10.8)
    fig.text(.035, .874, "Measured thickness outside the central 95% interval", size=13.3, color=INK, weight="bold")
    fig.text(.035, .848, "Bars give the percentage of observations in each tail. Dashed lines mark 2.5%.",
             size=10, color=INK)
    left, right = [.278, .638], [.563, .923]
    shade = "#f2f6f8"
    labels = ("Inside training hull", "Outside, within radius", "Beyond training radius")
    for j, (metric, color, title) in enumerate((
        ("below_lower", TEAL, "Thinner than predicted"),
        ("above_upper", OCHRE, "Thicker than predicted"),
    )):
        ax = fig.add_axes([left[j], .674, right[j]-left[j], .12])
        frame(ax)
        ax.set_title(title, loc="left", weight="bold", color=color, fontsize=11, pad=7)
        ax.set_ylim(2.55, -.55)
        for k, where in enumerate(("inside", "lateral", "radial")):
            group = data.loc[data.stratum == where, metric]
            percent = 100.*group.mean()
            ax.barh(k, percent, height=.45, color=color)
            ax.text(max(percent, 2.5)+.48, k, f"{percent:.1f}%", va="center", color=INK, size=9.5)
            if j == 0:
                ax.text(-.7, k, f"{labels[k]}  ({len(group):,})", ha="right", va="center",
                        color=INK, size=10)
        ax.set_yticks([])
        ax.set_xlim(0, 26)
        ax.set_xticks([0, 10, 20], ["0", "10%", "20%"])
        ax.axvline(2.5, lw=1, ls="--", color=INK)
    fig.text(.035, .605, "Beyond the farthest training site", size=13.3, color=INK, weight="bold")
    fig.text(.035, .58, "Each dot gives an eruption’s geometric mean ratio of predictive bed median to measurement.",
             size=10, color=INK)
    ax = fig.add_axes([.278, .082, .482, .443])
    frame(ax)
    positions = np.arange(len(case))
    ax.set_xlim(-5.64, 2.31)
    ax.set_ylim(len(case)-.5, -.5)
    ax.set_yticks(positions, [LABELS[s] for s in case.index])
    ax.axvline(0., color=INK, linewidth=1.1)
    ax.set_xticks(np.log([.005, .02, .1, .5, 1., 2., 5.]), ["1/200", "1/50", "1/10", "1/2", "1", "2", "5"])
    for y, row in enumerate(case.itertuples()):
        if y % 2 == 0:
            ax.axhspan(y-.5, y+.5, color=shade, zorder=-1, lw=0)
        color = OCHRE if row.bias < 0 else TEAL
        ax.hlines(y, 0, row.bias, color=color, lw=1.1)
        ax.scatter(row.bias, y, color=color, s=20, zorder=3)
        for x, val in zip((1.073, 1.207, 1.335), (row.count, row.below, row.above)):
            ax.text(x, y, str(val), ha="center", va="center", color=INK if val else "#748590",
                    transform=ax.get_yaxis_transform(), size=9.25)
    for x, label in ((1.073, "Sites"), (1.207, "Below"), (1.335, "Above")):
        ax.text(x, 1.024, label, ha="center", transform=ax.transAxes, color=INK, size=9.6, weight="bold")
    ax.text(.0, 1.024, "Prediction too thin", transform=ax.transAxes, color=OCHRE, size=10, weight="bold")
    ax.text(1., 1.024, "Too thick", ha="right", transform=ax.transAxes, color=TEAL, size=10, weight="bold")
    fig.text(.035, .025, "Below and above count measured beds outside their predictive intervals. "
             "The axis uses a logarithmic scale.", size=9.5, color=INK)
    fig.savefig(folder / "forecasts.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
