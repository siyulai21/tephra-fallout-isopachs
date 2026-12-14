"""Visualize the checked off-grid failure using its two neighboring rate nodes."""

import argparse
from bisect import bisect
from fractions import Fraction as Q
import json
from pathlib import Path
from zipfile import ZipFile

from matplotlib import pyplot as plt

from .calibration_minimax import roster
from .calibration_minimax_refine import PARENT, diagnostics, parent_records, sign_bounds
from .calibration_minimax_report import ARCHIVE, digest
from .calibration_tangent import check, read_number


KEY = "inner-Linf-e0.005-a0"
INK = "#102F43"
MUTED = "#465D6A"


def gap(points, adverse, divisions=128):
    """An exact rational mesh for display only, preserving the adverse point."""
    j = bisect(points, adverse)
    check(0 < j < len(points) and points[j-1] < adverse < points[j], "No off-grid point")
    lo, hi = points[j-1], points[j]
    return sorted({lo+(hi-lo)*Q(i, divisions) for i in range(divisions+1)} | {adverse})


def curve(survey, terms, multiplier, points):
    result = []
    for rate in points:
        low, high, _ = sign_bounds(survey, terms, rate)
        check(0 <= multiplier*(high-low) < Q("1e-10"), "Unresolved curve value")
        result.append(float(multiplier*(high+low)/2))
    return result


def series(output):
    _, selected, _ = parent_records()
    p = output/ARCHIVE
    receipt = json.loads((output/"receipt.json").read_text())
    check(receipt["files"][p.name] == digest(p), "Changed refined archive")
    with ZipFile(p) as archive:
        row = json.loads(archive.read(KEY+".json"))
    survey = roster()[KEY]
    test = diagnostics(survey, selected[KEY], row)
    check(test == row["diagnostics"] and test["reproduced"] and row["checks"]["target"],
          "Missing diagnostic")
    fault, = test["faults"]
    check(fault["grid_pass_only"] and fault["round"] == 1, "Missing interior witness")
    rate = read_number(fault["adverse"])
    first = row["history"][0]
    points = gap(list(map(read_number, first["rates"])), rate)
    raw = curve(survey, first["raw"], read_number(fault["grid_scale"]), points)
    final = curve(survey, row["estimator"], Q(1), points)
    return [1000*float(x) for x in points], points.index(rate), raw, final


def draw(x, j, raw, final):
    fig, ax = plt.subplots(figsize=(9.65, 5.3), facecolor="white")
    fig.subplots_adjust(left=.097, right=.962, bottom=.23, top=.746)
    fig.text(.035, .91, "An invalid certificate between two tested rates",
             color=INK, weight="bold", fontsize=17)
    fig.text(.035, .836, "Six inner circles  ·  0.5% relative tolerance  ·  "
             "No finite length cutoff or absolute error", color=MUTED, fontsize=10.8)
    ax.set(xlim=(x[0]-.04, x[-1]+.04), ylim=(-.36, 2.92))
    ax.axhspan(-1., 1., color="#F7EEEE", lw=0.)
    ax.axhline(1., ls=(0, (5, 3)), color="#5E6974", lw=.9)
    ax.axhline(0., color="#CDB8B5", lw=.9)
    for a in (x[0], x[-1]):
        ax.axvline(a, color="#B9CAD1", lw=.9)
    for line, color in [(raw, "#A53E2F"), (final, "#08706A")]:
        ax.plot(x, line, lw=2.2, color=color)
        ax.scatter([x[0], x[-1]], [line[0], line[-1]], s=35, color=color, zorder=4)
    ax.scatter([x[j]], [raw[j]], s=44, edgecolor="#A53E2F", color="white", lw=1.7, zorder=5)
    ax.annotate(f"G = {raw[j]:.3f}", (x[j], raw[j]), xytext=(38, 32),
                textcoords="offset points", color="#8A3026", fontsize=10.5,
                arrowprops=dict(arrowstyle="-", color="#8A3026"))
    ax.text(34.05, 2.25, "Refined coefficients", color="#08625F", weight="bold", fontsize=11.)
    ax.text(33.900, .12, "Grid proposal", color="#8A3026", weight="bold", fontsize=11.)
    ax.text(34.68, 1.1, "Required  G ≥ 1", color=MUTED, fontsize=10.)
    ax.set_ylabel("Majorant G", color=INK)
    ax.set_xlabel("Inverse thinning length (10⁻³ km⁻¹)", color=INK, labelpad=7)
    ax.tick_params(axis="both", colors=MUTED, length=3, labelsize=9.5)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#96A8B4")
    fig.text(.035, .052, "Filled dots mark adjacent nodes of the original grid. "
             "The first proposal is scaled to pass on all 257 nodes.", fontsize=10., color=MUTED)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PARENT/"refined")
    path = parser.parse_args().output
    figure = draw(*series(path))
    figure.savefig(path/"between.png", dpi=155)
    plt.close(figure)
