"""Make the bound and Monte Carlo figures from the archived pilot tables."""

import argparse
import csv
from math import exp
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, ScalarFormatter

from .volume_summary import ROOT
from .volume_trial import CASES, MODES

BLUE = "#153047"
GREY = "#456379"
LINE = "#d4dfe6"
TEAL = "#00766a"
PURPLE = "#6947a3"
RUST = "#ad410d"
NAMES = ("Enco", "Pollena", "Cordón Caulle")
SIZE = 11
FONT = {
    "font.family": "DejaVu Sans",
    "font.size": SIZE,
    "text.color": BLUE,
    "xtick.color": GREY,
    "ytick.color": BLUE,
    "axes.titlecolor": BLUE,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.bottom": False,
    "axes.spines.left": False,
}
ORDER = (
    (0, "original"),
    (0, "planar"),
    (0, "small"),
    (0, "reference"),
    (0, "large"),
    (1, "tapered"),
    (1, "small"),
    (1, "reference"),
    (1, "large"),
)
TAGS = (
    "Original amplitude",
    "Planar shift",
    "Volume ÷ 100",
    "Reference volume",
    "Volume × 100",
    "Original amplitude",
    "Volume ÷ 100",
    "Reference volume",
    "Volume × 100",
)


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def bounds(root):
    source = rows(root.parent / "continuous-volume/full.csv")
    old = {
        r["input_sha256"]: float(r["probability_floor_planet"])
        for r in source
        if r["mode"] == "crosswind-polar" and r["posterior"] == "full" and int(r["components"]) == 225792
    }
    data = {
        (r["case"], r["shape"], r["prior"]): float(r["gt_earth_upper"]) for r in rows(root / "bounds.csv")
    }
    fig, axes = plt.subplots(1, 3, figsize=(14.3, 6.2))
    fig.subplots_adjust(0.208, 0.235, 0.967, 0.767, 0.15)
    fig.text(
        0.024, 0.924, "Can the model still give a deposit larger than Earth?", weight="bold", fontsize=20
    )
    fig.text(
        0.025,
        0.853,
        "Arrows show the allowed side of each probability bound. Every label enters the calculation.",
        fontsize=13,
        color=GREY,
    )
    for panel, (name, (slug, _, _, digest), ax) in enumerate(zip(NAMES, CASES, axes, strict=True)):
        ax.set_title(name, pad=10)
        ax.set_xscale("log")
        ax.set_xlim(1.0e-11, 3.0)
        ax.set_ylim(6.6, -0.6)
        ax.set_xticks([1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0])
        ax.grid(which="major", axis="x", color=LINE, lw=0.86)
        ax.tick_params(length=0, pad=8)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(
            range(7),
            [
                "Original model",
                "Original shape    ÷100",
                "Reference",
                "×100",
                "Tapered shape    ÷100",
                "Reference",
                "×100",
            ]
            if panel == 0
            else [""] * 7,
        )
        ax.axhspan(-0.52, 0.52, color="#f7eee6", zorder=-4)
        ax.axhspan(3.5, 6.5, color="#f4f1f9", zorder=-5)
        if digest in old:
            value = old[digest]
            ax.axvline(value, color=RUST, lw=1.35, ls=(0, (3, 3)), zorder=1)
            ax.scatter([value], [0], s=72, color=RUST, marker=">", zorder=4)
            ax.hlines(0, value, 1.0, color=RUST, lw=1.9, zorder=3)
        else:
            ax.text(2.0e-10, 0.10, "No matched lower bound", color=GREY, fontsize=10)
        for j, mode in enumerate(MODES):
            for i, prior in enumerate(("small", "reference", "large")):
                y = 1 + j * 3 + i
                x = data[(slug, mode, prior)]
                colour = TEAL if j == 0 else PURPLE
                if x == 1.0:
                    ax.text(2.0e-10, y + 0.1, "Upper bound = 1", fontsize=10, color=colour)
                else:
                    ax.scatter(x, y, s=72, color=colour, marker="<", zorder=4)
                    ax.hlines(y, 1.0e-11, x, color=colour, lw=1.65, zorder=3)
    fig.text(
        0.025, 0.1, "►  Original amplitude and shape, lower bound", color=RUST, weight="bold", fontsize=11
    )
    fig.text(0.404, 0.1, "◄  Independent log volume, upper bounds", color=TEAL, weight="bold", fontsize=11)
    fig.text(
        0.025,
        0.033,
        "Each panel uses the same logarithmic probability scale. The two shifts divide or multiply the 24 prior volume centres by 100.",
        color=GREY,
        fontsize=11,
    )
    return fig


def ranges(root):
    data = {
        (r["case"], r["shape"], r["prior"], r["stream"]): exp(float(r["log_q975"]))
        for r in rows(root / "estimates.csv")
        if r["resolution"] == "final"
    }
    fig, axes = plt.subplots(1, 3, figsize=(14.3, 7.35))
    fig.subplots_adjust(0.208, 0.205, 0.967, 0.798, 0.15)
    fig.text(0.024, 0.932, "The upper volume limit moves between runs", weight="bold", fontsize=20)
    fig.text(
        0.025,
        0.866,
        "Posterior 97.5th percentile in km³. Each line spans four runs of 2,048 draws. The dark circle pools all 8,192.",
        fontsize=12.7,
        color=GREY,
    )
    ticks = ([10, 30, 100, 300, 1000, 3000], [5, 8, 12, 18, 26], [4, 5, 6, 7, 8])
    limits = ((9.0, 5200.0), (4.5, 28.0), (3.9, 8.25))
    line_y = [0.8, 1.8, 2.8, 3.8, 4.8, 6.6, 7.6, 8.6, 9.6]
    for panel, (name, (slug, *_), ax) in enumerate(zip(NAMES, CASES, axes, strict=True)):
        ax.set_title(name, pad=9)
        ax.set_xscale("log")
        ax.set_xticks(ticks[panel])
        ax.set_xlim(*limits[panel])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.grid(axis="x", color=LINE, lw=0.86)
        ax.set_ylim(10.2, -0.35)
        ax.set_yticks(line_y, TAGS if panel == 0 else [""] * len(TAGS))
        ax.tick_params(length=0, pad=6)
        ax.axhspan(-0.31, 0.24, color="#e2f0ee", zorder=-4)
        ax.axhspan(5.46, 6.01, color="#eeeaf6", zorder=-4)
        ax.text(
            0.022, 0.962, "Original shape", weight="bold", color=TEAL, transform=ax.transAxes, fontsize=10.6
        )
        ax.text(
            0.022, 0.415, "Tapered shape", weight="bold", color=PURPLE, transform=ax.transAxes, fontsize=10.6
        )
        for (j, prior), y in zip(ORDER, line_y, strict=True):
            key = slug, MODES[j], prior
            values = [data[(*key, str(r))] for r in range(4)]
            colour = TEAL if j == 0 else PURPLE
            ax.hlines(y, min(values), max(values), color=colour, lw=2.35, zorder=3)
            ax.scatter(values, [y] * 4, color=colour, s=25, zorder=4)
            ax.scatter([data[(*key, "all")]], [y], edgecolor="white", color=BLUE, s=73, lw=1.25, zorder=5)
    fig.text(
        0.025,
        0.093,
        "The panels use different log scales. Runs share the same underlying proposal draws across the priors for each shape.",
        fontsize=11.3,
        color=GREY,
    )
    fig.text(
        0.025,
        0.038,
        "The ranges show simulation variability in an estimated percentile. Interval width and predictive coverage require separate checks.",
        fontsize=11.3,
        color=GREY,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(FONT):
        for name, plot in [("tail-bounds", bounds), ("stream-ranges", ranges)]:
            fig = plot(ROOT)
            fig.savefig(args.output / (name + ".png"), dpi=153, facecolor="white")
            plt.close(fig)


if __name__ == "__main__":
    main()
