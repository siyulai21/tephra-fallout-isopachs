"""Draw the descriptive example and the across-survey scores from the wind study."""
import argparse
import csv
from io import StringIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Wedge

from .phase_wind_maps import library_contours, map_median, overlap, truth_contours
from .phase_winds import HERE, WORLDS, fit, survey, training

INK, GREY, JOINT, FREE = "#132e44", "#52667a", "#b84215", "#006b78"


def xy(radius, angle):
    a = np.deg2rad(angle)
    return radius*np.sin(a), radius*np.cos(a)


def footprint(ax, world, rings):
    # First indexed mask, fold and error realization. Both worlds have the
    # same distal data and total. Only the spatial share field differs.
    post = fit(world, 0, 0, 0, .5)
    true = truth_contours(world, 192)[0]
    median = map_median(rings, post["joint"].total)
    free = map_median(rings, post["free"].total)
    if not np.allclose(true, free, atol=1e-7, rtol=0):
        raise ValueError("The illustrative free footprint changed")
    az = np.arange(len(true))*360/len(true)
    ax.add_patch(Wedge((0, 0), 200, 22.5, 112.5, color="#fbf1d8"))
    ax.text(40, 75, "Withheld", color="#76581f", ha="center", size=10)
    ax.fill(*xy(true, az), facecolor="#97d8d6", edgecolor=FREE, lw=1.1, alpha=.8)
    for edge in (-22.5, 67.5):
        ax.plot(*xy(np.array([0., 200.]), edge), color="#906f34", ls=":", lw=.85)
    ax.plot(*xy(np.r_[median, median[0]], np.r_[az, 360]), lw=2.4, color=JOINT)
    reports = training(survey(world, 0, 0), 0)
    for label, shape, size in (("part", "o", 13), ("total", "s", 27)):
        group = [r for r in reports if (r.label == "T") == (label == "total")]
        ax.scatter(*xy(np.array([p.radius for p in group]), [45*p.sector for p in group]),
                   color=INK, s=size, marker=shape, edgecolors="none", zorder=4)
    ax.plot(0, 0, "+", color="white", mew=1.7, ms=6)
    ax.set(xlim=(-53, 133), ylim=(-76, 110), aspect="equal",
           xticks=[0, 50, 100], yticks=[-50, 0, 50, 100])
    ax.tick_params(colors=GREY, length=3, labelsize=9)
    ax.set_xlabel("East (km)", color=GREY)
    ax.set_title(world.title(), fontweight="bold", loc="left", pad=12)
    ax.text(128, -69, f"Overlap  {overlap(median, true):.1%}", ha="right",
            color=INK, size=10, weight="bold")


def scores(ax):
    with (HERE/"means.csv").open(encoding="utf-8", newline="") as stream:
        values = {(v["world"], v["method"]): float(v["crps"])
                  for v in csv.DictReader(stream) if v["long"] == "0.5"}
    y = np.arange(len(WORLDS))
    for i, world in enumerate(WORLDS):
        ax.plot([values[world, m] for m in ("joint", "free")], [i, i],
                lw=2.5, color="#a7bac5", zorder=1)
    for key, name, color, marker in (("joint", "Joint", JOINT, "o"), ("free", "Free", FREE, "D")):
        ax.scatter([values[world, key] for world in WORLDS], y, color=color, marker=marker,
                   s=50, label=name, edgecolors="white", linewidths=.6, zorder=3)
    ax.set(xlim=(-.018, .52), ylim=(7.5, -.6), yticks=y, yticklabels=[s.title() for s in WORLDS])
    ax.set_title("Mean error score", loc="left", weight="bold", pad=12)
    ax.set_xlabel("Log-thickness CRPS  ·  lower is better", color=GREY)
    ax.tick_params(axis="x", length=3, colors=GREY, labelsize=9)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.grid(axis="x", color="#e3eaed", lw=.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncol=2, frameon=False, columnspacing=.9, handletextpad=.2)


def draw(destination):
    with mpl.rc_context({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": "#afc1c9",
                         "axes.spines.right": False, "axes.spines.top": False, "ytick.color": INK,
                         "svg.fonttype": "none", "svg.hashsalt": "tephra-winds"}):
        fig = plt.figure(figsize=(13, 5.6), facecolor="white")
        fig.text(.044, .944, "One total deposit, two ways to divide the layers",
                 size=18, weight="bold")
        fig.text(.061, .886, "Synthetic 1 cm footprints  •  first survey", color=GREY, size=12)
        fig.text(.75, .886, "All 32 surveys per world", color=GREY, size=12)
        rings = library_contours(192)[:, 0, :]
        for i, world in enumerate(("turned", "recombined")):
            ax = fig.add_axes([.046+.305*i, .245, .27, .555])
            footprint(ax, world, rings)
            if i == 0:
                ax.set_ylabel("North (km)", color=GREY)
        scores(fig.add_axes([.75, .245, .225, .555]))
        fig.text(.045, .085, "Teal area", color=FREE, weight="bold")
        fig.text(.110, .085, "Truth and free median")
        fig.text(.305, .085, "Orange line", color=JOINT, weight="bold")
        fig.text(.385, .085, "Joint median")
        fig.text(.045, .037, "Training sites", weight="bold")
        fig.text(.14, .037, "Dots show a single layer. Squares show both layers together.")
        fig.text(.656, .085, "Joint and free differ in how strongly the layer")
        fig.text(.656, .037, "split is tied to the shape of the total deposit.")
        output = StringIO()
        fig.savefig(output, format="svg", metadata={"Date": None, "Title": "Two splits of one total"})
        plt.close(fig)
        svg = "\n".join(line.rstrip() for line in output.getvalue().splitlines()) + "\n"
        destination.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    draw(parser.parse_args().output)
