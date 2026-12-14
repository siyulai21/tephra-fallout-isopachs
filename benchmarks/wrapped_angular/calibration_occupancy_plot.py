"""Plot the joint probability of missing labels before and after posterior sampling."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

from .calibration_archive_plot import ENVELOPE, INK, JOINT, LABELS
from .calibration_occupancy_mass import TARGETS
from .calibration_occupancy_report import report
from .calibration_receipts import require

POINTS = {
    "cordon-caulle-2011": "Cordón Caulle 2011", "el-chichon-1982": "El Chichón 1982",
    "fuji-1707": "Fuji 1707", "mocho-enco": "Enco", "mount-st-helens-1980": "Mount St. Helens 1980",
    "tambora": "Tambora", "vesuvius-pollena-472": "Vesuvius, Pollena 472",
}
NAMES = {**LABELS, **POINTS}
TITLES = ("First selection", "Full component", "Regional prior", "Transport")


def ordered(tables):
    checks = tables["checks"].set_index("survey")
    losses = tables["losses"]
    require(checks.index.is_unique and set(checks.index) == set(NAMES)
            and set(checks.status) == {"complete"} and set(losses.status) == {"complete"}
            and set(checks[checks.bounds == 0].index) == set(POINTS),
            "Expected 29 verified historical packets")
    require(len(losses) == 29*len(TARGETS) and not losses.duplicated(["survey", "level"]).any(),
            "Expected every registered probability")
    rows = losses.set_index(["survey", "level"])
    for a, b in (("lower", "estimate_min"), ("estimate_min", "estimate_max"), ("estimate_max", "upper")):
        require(np.all(rows[a] <= rows[b]+1.e-12), "Crossed probability bounds")
    require(rows.lower.min() >= 0. and rows.upper.max() <= 1.+1.e-12, "Invalid missing probability")
    return checks.loc[list(NAMES)], rows


def panel(axis, y, rows, bounded):
    ticks = [0., 2.e-5, 1.e-3, .025, 1.]
    axis.set_xscale("symlog", linthresh=1.e-6, linscale=.5)
    axis.set_xlim(-.7e-6, 2.)
    axis.set_xticks(ticks, ("0", "20", "1k", "25k", "1M"))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.tick_params(axis="x", labelsize=10., colors=INK, length=0., pad=5)
    axis.set_yticks([])
    axis.set_ylim(y[-1]+.65, -.7)
    axis.spines[:].set_visible(False)
    for value in ticks:
        emphasized = value in (2.e-5, .025)
        axis.axvline(value, color="#91a3af" if emphasized else "#dce3e9", lw=.8,
                     linestyle=(0, (3, 3)) if emphasized else "-", zorder=1)
    for i in y[::2]:
        axis.axhspan(i-.48, i+.48, color="#f0f5f7", ec="none", zorder=0)
    axis.axhline(len(LABELS), color="#96a7b3", lw=.8)
    for keep, tone, marker in ((bounded, JOINT, "o"), (~bounded, ENVELOPE, "D")):
        selected = rows.loc[keep]
        position = y[keep]
        axis.hlines(position, selected.lower, selected.upper, color=tone, lw=3.7, zorder=2)
        axis.hlines(position, selected.estimate_min, selected.estimate_max, color=INK, lw=1., zorder=3)
        for col in ("estimate_min", "estimate_max"):
            axis.plot(selected[col], position, linestyle="none", marker=marker, color=tone,
                      markeredgecolor="white", markeredgewidth=.35, markersize=5.2, zorder=4)


def figure(tables):
    checks, losses = ordered(tables)
    fig, axes = plt.subplots(1, 4, figsize=(14.6, 11.2), sharey=True)
    fig.subplots_adjust(left=.229, right=.98, top=.831, bottom=.121, wspace=.115)
    fig.text(.032, .948, "Posterior probability of labels absent from a stored fit",
             fontsize=19, weight="bold", color=INK)
    fig.text(.032, .911, "The first column counts losses at the first selection only. The final three use all positive weights and progressively coarser labels.",
             fontsize=11.2, color=INK)
    fig.text(.032, .856, "Survey", fontsize=11.3, color=INK, weight="bold")
    fig.text(.211, .856, "Count", fontsize=11.3, color=INK, weight="bold", ha="right")
    y = np.arange(len(checks), dtype=float)
    y[len(LABELS):] += 1.
    bounded = checks.bounds.to_numpy() > 0
    for level, title, axis in zip(TARGETS, TITLES, axes, strict=True):
        rows = losses.xs(level, level="level").loc[checks.index]
        panel(axis, y, rows, bounded)
        axis.set_title(title, weight="bold", color=INK, fontsize=11.7, pad=15)
    for i, row in enumerate(checks.itertuples()):
        shade = INK if row.bounds else ENVELOPE
        yfig = fig.transFigure.inverted().transform(axes[0].transData.transform((0., y[i])))[1]
        fig.text(.032, yfig, NAMES[row.Index], color=shade, fontsize=10.3, va="center")
        fig.text(.211, yfig, f"{row.full_labels:,}", color=shade, fontsize=10.3, va="center", ha="right")
    fig.text(.032, .067, "Counts give distinct full components with positive weight. Horizontal scales show parts per million, linear below 1 ppm and logarithmic above.",
             fontsize=10.4, color=INK)
    keys = [
        Line2D([], [], label="Bounded readings, estimates and simultaneous 95% limits",
               marker="o", color=JOINT, lw=2.),
        Line2D([], [], label="Point controls, direct Gaussian sums",
               marker="D", markersize=5., color=ENVELOPE, linestyle="none"),
        Line2D([], [], label="20 ppm and 2.5%", color="#758c99", lw=.9, linestyle=(0, (3, 3))),
    ]
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(.5, .012), ncols=3,
               frameon=False, fontsize=10.2, labelcolor=INK)
    return fig


def plot(folder):
    fig = figure(report(folder))
    try:
        fig.savefig(folder/"absent.png", dpi=150, facecolor="white", metadata={"Software": "Matplotlib"})
    finally:
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    plot(parser.parse_args().output)
