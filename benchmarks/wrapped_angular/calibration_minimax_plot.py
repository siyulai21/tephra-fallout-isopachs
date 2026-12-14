"""Decision table for complete-ring designs after full solver-free replay."""

import argparse
import csv
from fractions import Fraction as Q
import json
from math import isfinite, log
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from .calibration_minimax import ABSOLUTE, LAYOUTS, RELATIVE, SCALES, check, roster
from .calibration_minimax_report import ARCHIVE, STUDY, digest


INK = "#112E41"
MUTED = "#425D6D"
PALETTE = LinearSegmentedColormap.from_list(
    "factors", ("#EDF7F5", "#B5E5DD", "#8ECCC5", "#FCC87C", "#E38B58", "#AC4E23")
)
NAMES = ("Inner six", "Nearby additions", "Distant additions", "Wider spacing", "Twelve rings")


def inventory(rows):
    cases = roster()
    values = {}
    for row in rows:
        key = row["key"]
        check(key in cases, "Unknown registered case")
        survey = cases[key]
        ident = (survey.layout, survey.relative, survey.absolute, survey.longest)
        check(ident not in values and row["target"] in ("True", "False"), "Duplicate or invalid case")
        value = None
        if row["target"] == "True":
            lo, hi = Q(row["factor_lower"]), Q(row["factor_upper"])
            check(1 <= lo <= hi <= Q("1.0001")*lo and isfinite(float(hi)), "Invalid error factors")
            value = float(hi)
        values[ident] = value
    check(len(values) == len(cases), "Missing design")
    return values


def number(v):
    if v < 2:
        return f"{v:.3f}"
    if v < 10:
        return f"{v:.2f}"
    return f"{v:,.1f}" if v < 100 else f"{v:,.0f}"


def draw(values):
    end = max(1.1, max((x for x in values.values() if x is not None), default=1.))
    fig = plt.figure(figsize=(12.4, 8.0), facecolor="white")
    ax = fig.add_axes([.026, .16, .968, .662])
    ax.set(xlim=(-3.65, 8.27), ylim=(10.72, -1.4))
    ax.axis("off")
    fig.text(.036, .937, "How far could an estimate miss the volume?", weight="bold", fontsize=20,
             color=INK)
    fig.text(.036, .89, "Worst multiplicative factor from full-circle means  ·  "
             "Minimum volume 25 km³  ·  Smaller is better", fontsize=12., color=MUTED)
    for i, absolute in enumerate(ABSOLUTE):
        x0 = 4.2*i
        title = ("Relative tolerance alone", "Plus 0.005 cm per ring")[i]
        ax.text(x0+2, -1., title, color=INK, fontsize=12.7, weight="bold", ha="center")
        for j, length in enumerate(SCALES):
            ax.text(x0+j+.5, -.3, f"{length:,}" if length else "∞", color=MUTED,
                    fontsize=11., ha="center")
        for k, rel in enumerate(RELATIVE):
            for p, (layout, name) in enumerate(zip(LAYOUTS, NAMES, strict=True)):
                y = p+5.4*k
                if not i:
                    if not p:
                        ax.text(-3.45, y+2.5, ("0.5%", "5%")[k], weight="bold", color=INK,
                                ha="left", va="center", fontsize=14.)
                    ax.text(-.15, y+.5, name, ha="right", va="center", color=INK, fontsize=11.)
                for j, length in enumerate(SCALES):
                    factor = values[layout, Q(rel), Q(absolute), length]
                    x = x0+j
                    level = log(factor)/log(end) if factor else 0.
                    color = PALETTE(level) if factor else "#EDF0F1"
                    ax.add_patch(plt.Rectangle((x, y), 1., 1., fc=color, ec="white", lw=2.))
                    ax.text(x+.5, y+.5, number(factor) if factor else "—", ha="center", va="center",
                            color="white" if level > .915 else INK, fontsize=11., weight="bold")
    ax.text(-3.45, -.3, "Error", color=MUTED, fontsize=10.5)
    ax.text(-.15, -.3, "Ring design", color=MUTED, fontsize=10.5, ha="right")
    fig.text(.036, .113, "Columns show the longest allowed exponential length in km. "
             "The ∞ column permits a uniform component.", fontsize=10.5, color=INK)
    fig.text(.036, .068, "Cells show rounded upper factors. Color uses a common log scale. "
             "A dash marks an unresolved numerical target.", fontsize=10.5, color=MUTED)
    return fig


def plot(output):
    signature = json.loads((output/"receipt.json").read_text())
    for filename in ("conditions.csv", ARCHIVE):
        check(digest(output/filename) == signature["files"][filename], "Recheck the source calculation first")
    with (output/"conditions.csv").open() as table:
        chart = draw(inventory(csv.DictReader(table)))
    chart.savefig(output/"designs.png", dpi=156)
    plt.close(chart)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY/"minimax")
    plot(parser.parse_args().output)
