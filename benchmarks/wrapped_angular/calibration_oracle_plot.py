"""Compare the original angular and coupled fits with their registered resolution checks."""

import argparse
from csv import DictReader
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, NullLocator
import numpy as np

from .calibration_oracle_rank import SENSITIVITY
from .calibration_receipts import require
from .calibration_runs import STUDY

FAMILIES = {"single": "Single pulse", "fork": "Forked fan", "secondary": "Secondary peak", "diffuse": "Diffuse tail"}
COLUMNS = {"angular8": "Separate rings, order eight", "free_rms": "Coupled basis", "ball_upper": "99.9% prior ball"}
COLORS = ("#1b877a", "#275f9f", "#b94226")
INK = "#112b40"


def coordinates(folder):
    with (folder/"floors.csv").open() as handle:
        records = list(DictReader(handle))
    require(len(records) == 72 and all(r["passed"] == "True" for r in records), "Check primary results first")
    baseline = [r for r in records if r["mode"] == "local-direction"]
    require(len(baseline) == 24, "Missing baseline grid")
    result = {}
    for shape in FAMILIES:
        group = [r for r in baseline if r["shape"] == shape]
        seeds = sorted({r["seed"] for r in group})
        mapping = {(r["seed"], r["rings"]): r for r in group}
        require(len(seeds) == 3 and len(mapping) == 6, "Unpaired resolution grid")
        grids = [np.array([[float(mapping[seed, n][key]) for seed in seeds] for key in COLUMNS])
                 for n in ("24", "48")]
        result[shape] = grids[1], grids[1]-grids[0]
    return result


def plot(folder, output):
    data = coordinates(folder)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 6.9), gridspec_kw={"width_ratios": [1.25, 1.]})
    fig.subplots_adjust(left=.16, right=.965, top=.69, bottom=.16, wspace=.18)
    fig.text(.035, .91, "How closely can one field match the known deposit?", color=INK,
             fontsize=19.2, weight="bold")
    fig.text(.035, .853, "The oracle sees the entire noiseless grid. Each row shows three layouts under local-direction.",
             color=INK, fontsize=11.6)
    elements = [Line2D([], [], color=color, marker="o", markeredgewidth=.65, markeredgecolor="white",
                       label=label, ms=7., lw=2.) for color, label in zip(COLORS, COLUMNS.values(), strict=True)]
    fig.legend(handles=elements, loc="center", bbox_to_anchor=(.52, .785), frameon=False, ncols=3,
               labelcolor=INK, fontsize=11.1)
    for axis in (left, right):
        axis.spines[:].set_visible(False)
        axis.set_ylim(3.47, -.47)
        axis.set_yticks(np.arange(4), list(FAMILIES.values()) if axis is left else [""]*4)
        axis.tick_params(axis="both", length=0., pad=7., colors=INK, labelsize=10.5)
        axis.grid(axis="x", color="#d7e1e8", linewidth=.75)
        axis.set_axisbelow(True)
        for y in np.arange(.5, 3., 1.):
            axis.axhline(y, color="#dde5eb", lw=.75)
    left.set_xscale("log")
    left.set_xticks([.0001, .001, .01, .1], ["0.0001", "0.001", "0.01", "0.1"])
    left.xaxis.set_minor_locator(NullLocator())
    left.xaxis.set_minor_formatter(NullFormatter())
    left.set_xlim(.00007, .22)
    left.set_title("Minimum error on the fine grid", fontsize=12.5, color=INK, weight="bold", pad=7.)
    left.set_xlabel("Volume-weighted log RMS, logarithmic scale", fontsize=10., color=INK, labelpad=9.)
    right.set_title("Change when resolution doubles", fontsize=12.5, color=INK, weight="bold", pad=7.)
    right.set_xlim(-.026, .05)
    right.set_xticks([-.02, 0., .02, .04], ["−0.02", "0", "+0.02", "+0.04"])
    for x in (-SENSITIVITY, SENSITIVITY):
        right.axvline(x, color="#7b8793", ls=(0, (4, 3)), lw=1.)
    right.axvline(0., color=INK, lw=.88)
    right.set_xlabel("Fine minus coarse log RMS", fontsize=10., color=INK, labelpad=9.)
    for y, (shape, (floor, shift)) in enumerate(data.items()):
        for axis, values in ((left, floor), (right, shift)):
            for j, color in enumerate(COLORS):
                position = y+(j-1)*.2
                x = values[j]
                if shape == "single" and axis is left and j == 0:
                    require(x.max() <= 1.e-8, "Single pulse failed")
                    axis.text(.00025, position, "Zero", va="center", ha="center", color=color, fontsize=10.)
                    continue
                low, high = axis.get_xlim()
                require(low < x.min() and x.max() < high, "One of the results falls outside the figure")
                axis.plot([x.min(), x.max()], [position]*2, lw=2., color=color)
                axis.scatter(x, position+np.array([-.038, 0., .038]), s=29., c=color,
                             edgecolors="white", linewidths=.5, zorder=4)
    fig.text(.035, .035, "Fine grid 48 × 96. Coarse grid 24 × 48. Dashed lines mark the prespecified ±0.02 threshold.",
             fontsize=10.4, color=INK)
    fig.savefig(output, dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--folder", type=Path, default=STUDY/"representation")
    args = parser.parse_args()
    plot(args.folder, args.output)
