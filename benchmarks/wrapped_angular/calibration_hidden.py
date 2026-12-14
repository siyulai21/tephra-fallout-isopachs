"""Illustrate two known truths using exactly the same archived survey."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

from .calibration_reference import METRIC, log_fields
from .calibration_replay import check_truth, old_data
from .calibration_runs import FROZEN

LEVELS = (.5, 2., 8., 32., 128., 512., 2048.)
COLORS = ("#e6f3ee", "#b4dfd7", "#70c3c2", "#3093ac", "#225c8a", "#193258")
INK = "#13293d"
EDGE = "#a8321d"


def plot(output):
    case = FROZEN / "invisible_sector-90"
    meta, _ = check_truth(case)
    data = old_data(case)
    shape = meta["design"]
    first, second = log_fields(shape, data.xy)
    np.testing.assert_allclose(first, second, rtol=0., atol=1.e-14)
    positions = data.xy * METRIC
    axis = np.linspace(-355., 355., 711)
    xy = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2) / METRIC
    thickness = np.exp(log_fields(shape, xy)).reshape(2, len(axis), len(axis))
    for level in LEVELS[:2]:
        np.testing.assert_array_equal(thickness[0] >= level, thickness[1] >= level)
    cmap = ListedColormap(COLORS)
    norm = BoundaryNorm(LEVELS, len(COLORS))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 7.9))
    fig.subplots_adjust(top=.762, bottom=.181, left=.087, right=.968, wspace=.135)
    fig.text(.035, .928, "Two deposits with identical observations", fontsize=20., weight="bold", color=INK)
    fig.text(.035, .877,
             f"Both fields agree at all {len(first)} survey sites and share the same 0.5 and 2 cm contours.",
             fontsize=12.5, color=INK)
    titles = ["Radial background", "Background and hidden lobe"]
    for i, ax in enumerate(axes):
        field = thickness[i]
        image = ax.contourf(axis, axis, field, levels=LEVELS, cmap=cmap, norm=norm)
        ax.contour(axis, axis, field, levels=LEVELS[:2], colors=INK, linewidths=(1., .9))
        ax.add_patch(Circle((100., 100.), 50., edgecolor=EDGE, facecolor="none", linestyle=(0, (4, 2)), lw=1.75))
        ax.plot(*positions.T, "o", ms=4.6, color="white", markeredgecolor=INK, markeredgewidth=.8)
        ax.plot(0., 0., "^", ms=8., color=EDGE, markeredgecolor="white", markeredgewidth=.9)
        ax.set_title(f"{titles[i]}     {meta['truth_volume_km3'][i]:.2f} km³", color=INK, weight="bold",
                     fontsize=12.8, pad=9)
        ax.set_aspect("equal")
        ax.spines[:].set_visible(False)
        ticks = np.arange(-300, 301, 150)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks, ticks if not i else [""]*len(ticks))
        ax.tick_params(length=0., labelsize=9.8, colors=INK)
        ax.set_xlabel("East (km)", color=INK)
        if not i:
            ax.set_ylabel("North (km)", color=INK)
    elements = [
        Line2D([], [], marker="o", ls="", color="white", markeredgecolor=INK, label="Survey site"),
        Line2D([], [], marker="^", ls="", color=EDGE, label="Vent"),
        Line2D([], [], linestyle=(0, (4, 2)), color=EDGE, label="Unmeasured disk, 50 km radius"),
    ]
    fig.legend(handles=elements, ncols=3, loc="upper center", bbox_to_anchor=(.5, .862),
               fontsize=10.7, frameon=False, labelcolor=INK)
    bar = fig.colorbar(image, cax=fig.add_axes((.317, .068, .56, .023)), orientation="horizontal")
    bar.outline.set_visible(False)
    bar.set_ticks(LEVELS, labels=[f"{level:g}" for level in LEVELS])
    bar.ax.tick_params(labelsize=9.8, length=0., pad=4., colors=INK)
    fig.text(.287, .073, "True thickness (cm)", ha="right", color=INK, fontsize=11.)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot(parser.parse_args().output)
