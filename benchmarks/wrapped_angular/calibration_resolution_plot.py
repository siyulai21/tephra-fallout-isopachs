"""Show the numerical asymmetry of one fixed 1 cm overlap comparison."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .calibration_design import METRIC, layout, true_log_cm
from .calibration_inputs import read
from .calibration_resolution import SHIFT
from .calibration_runs import STUDY

INK, ORIGINAL, ROTATED = "#143246", "#16638D", "#A84818"
OVERLAP = "#BEDFD6"


def footprint(points, shift):
    return true_log_cm("secondary", points / METRIC, shift)


def plot(source, path):
    _, xy, weights = read(source / "inputs.npz")
    seed = 191411
    data = pd.read_csv(source / "resolution.csv")
    rows = data.loc[(data["shape"] == "secondary") & (data.seed == seed) & (data.level_cm == 1.)]
    b = layout(seed)[0]
    east, north = (xy * METRIC).T
    c, s = np.cos(b), np.sin(b)
    probes = np.column_stack((east * c - north * s, east * s + north * c))
    x, y = np.meshgrid(np.linspace(-160., 360., 620), np.linspace(-50., 470., 620))
    points = np.column_stack((x.ravel(), y.ravel()))
    base = footprint(points, 0.).reshape(x.shape)
    real = footprint(probes, 0.) >= 0.
    fig, axes = plt.subplots(1, 2, figsize=(11., 7.6), sharey=True)
    fig.subplots_adjust(left=.085, right=.975, top=.79, bottom=.18, wspace=.1)
    fig.text(.045, .942, "Equal rotations can give unequal overlap scores", size=19., weight="bold", color=INK)
    truth = rows.rotated_iou.iloc[0]
    fig.text(.046, .899, f"The 1 cm footprint overlaps its rotated copy by {truth:.3f} in either direction. "
             "The two integration grids sample different parts of the edges.", size=10.5, color=INK)
    for ax, sign, direction in zip(axes, (1, -1), ("clockwise", "anticlockwise"), strict=True):
        position = sign * SHIFT
        comparison = footprint(points, position).reshape(x.shape)
        for field in (base, comparison):
            if max(field[:, [0, -1]].max(), field[[0, -1], :].max()) >= 0.:
                raise ValueError("Clipped contour")
        candidate = footprint(probes, position) >= 0.
        scores = ((weights * (real & candidate).reshape(weights.shape)).sum(axis=1)
                  / (weights * (real | candidate).reshape(weights.shape)).sum(axis=1))
        np.testing.assert_allclose(scores, rows[f"probe_iou_{direction}"], atol=1e-11)
        ax.set_facecolor("#FCFCFA")
        ax.set_aspect("equal")
        ax.set_axisbelow(True)
        ax.grid(color="#E3E9E9", linewidth=.65)
        ax.contourf(x, y, base, [0., 100.], colors=["#DBEAF3"])
        ax.contourf(x, y, comparison, [0., 100.], colors=["#F9E5D9"])
        ax.contourf(x, y, np.minimum(base, comparison), [0., 100.], colors=[OVERLAP])
        ax.contour(x, y, base, [0.], colors=[ORIGINAL], linewidths=1.45)
        ax.contour(x, y, comparison, [0.], colors=[ROTATED], linewidths=1.45, linestyles="--")
        delta = real ^ candidate
        ax.scatter(*probes[delta].T, s=.012 * weights.ravel()[delta], color=INK, alpha=.75, linewidths=0.)
        ax.scatter(0., 0., s=36, marker="^", facecolor=INK, edgecolor="white", linewidth=.5, zorder=5)
        ax.text(-21., -23., "Vent", ha="right", va="top", size=9, color=INK)
        ax.set_title(f"11.25° {direction}    {scores.mean():.3f}", pad=13, size=13, weight="bold", color=INK)
        ax.text(.965, .048, f"Grids   {scores[0]:.3f}  /  {scores[1]:.3f}", transform=ax.transAxes,
                ha="right", color=INK, size=9.2)
        ax.set_xlabel("Crosswind distance (km)", color=INK, labelpad=6)
        ax.tick_params(colors=INK, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#BDC9CF")
    axes[0].set_ylabel("Distance along the original bearing (km)", color=INK, labelpad=7)
    fig.legend(
        handles=[Line2D([], [], color=ORIGINAL, label="Original footprint"),
                 Line2D([], [], color=ROTATED, linestyle="--", label="Rotated footprint"),
                 Patch(facecolor=OVERLAP, label="Overlap"),
                 Line2D([], [], color=INK, marker="o", alpha=.8, ls="", markersize=5,
                        label="Sample in just one footprint")],
        loc="lower center", bbox_to_anchor=(.52, .057), frameon=False, ncols=4, fontsize=10., labelcolor=INK,
    )
    fig.text(.5, .027, "Secondary field, seed 191411. Dot area is proportional to integration weight. "
             "Scores average intersection over union on two grids of 2,048 points.",
             ha="center", size=9., color=INK)
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=STUDY / "synthetic")
    parser.add_argument("--output", type=Path, default=STUDY / "resolution/rotation.png")
    args = parser.parse_args()
    plot(args.source, args.output)
