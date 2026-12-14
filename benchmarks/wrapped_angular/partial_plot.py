"""Plot recovered map and geographic prediction contrasts under three minimum assumptions."""

import argparse
import csv
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .partial_archive import CASES, LAWS, HERE

INK = "#162f44"
SECONDARY = "#455f71"
COLORS = ["#00786f", "#af5219", "#4e54a4"]
NAMES = ["Mount St Helens", "Tajogaite", "Chaitén"]


def load(source):
    with (source / "maps.csv").open(encoding="utf-8", newline="") as f:
        values = {(r["case"], r["law"]): 100 * (float(r["integral_ratio"]) - 1) for r in csv.DictReader(f)}
    with (source / "paired.csv").open(encoding="utf-8", newline="") as f:
        changes = {
            (r["case"], r["alternative"], r["fold"]): [
                float(r[name]) for name in ["log_score_gain", "abs_log_error_reduction"]
            ]
            for r in csv.DictReader(f)
            if (r["base"], r["design"], r["kind"]) == ("point", "geographic", "point")
        }
    return values, changes


def contrast(source):
    effects, gains = load(source)
    fig = Figure(figsize=(12.8, 7.05), facecolor="white")
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [0.86, 1.14, 1.09]})
    fig.subplots_adjust(left=0.247, right=0.955, bottom=0.175, top=0.772, wspace=0.17)
    fig.text(
        0.034,
        0.93,
        "What changes when the exposed thickness is a minimum?",
        size=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.878,
        "Each row compares a reporting assumption with fitting the visible depth as an exact measurement.",
        size=11.6,
        color=SECONDARY,
    )
    titles = ["Median map volume", "Bed log score", "Absolute log error"]
    labels = ["Change from point fit (%)", "Gain in log density", "Reduction in error"]
    ticks = [[-5, 0, 5, 10, 15, 20, 25], [-0.8, -0.4, 0, 0.4, 0.8, 1.2, 1.6], [-0.3, 0, 0.3, 0.6, 0.9]]
    limits = [(-6, 28), (-0.95, 1.69), (-0.36, 0.93)]
    for j, ax in enumerate(axes):
        ax.set_title(titles[j], size=12.3, pad=13, color=INK, weight="bold")
        ax.set_ylim(-1.2, 10.15)
        ax.set_xticks(ticks[j])
        ax.set_xlim(*limits[j])
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, pad=6, labelsize=9.7, labelcolor=SECONDARY)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde6ea", lw=0.7)
        ax.axvline(0, color=SECONDARY, lw=1.05)
        ax.spines[:].set_visible(False)
        ax.set_xlabel(labels[j], size=10.7, labelpad=6, color=SECONDARY)
        for y in (6.5, 2.5):
            ax.axhline(y, lw=0.9, color="#ccd7dc")
    for i, (case, title) in enumerate(zip(CASES, NAMES, strict=True)):
        t = axes[0].get_yaxis_transform()
        axes[0].text(
            -1.05, 8.5 - 4 * i, title, ha="left", va="center", size=11, weight="bold", color=INK, transform=t
        )
        for k, (law, label, c) in enumerate(
            zip(LAWS[1:], ["Threshold", "Uniform", "High"], COLORS, strict=True)
        ):
            y = 9.5 - 4 * i - k
            ax = axes[0]
            ax.text(-0.056, y, label, ha="right", va="center", color=c, size=10.5, transform=t)
            delta = effects[case, law]
            ax.hlines(y, 0, delta, linewidth=13, color=c)
            ax.text(
                max(0, delta) + 0.92 if delta < 21 else delta - 1,
                y,
                f"{delta:+.1f}",
                ha="left" if delta < 21 else "right",
                va="center",
                color=INK if delta < 21 else "white",
                fontsize=9.5,
                weight="bold",
            )
            for a, axis in enumerate(axes[1:]):
                vals = [gains[case, law, str(b)][a] for b in range(4)]
                axis.plot([min(vals), max(vals)], [y] * 2, lw=1.25, color="#90a5b1")
                axis.scatter(vals, [y] * 4, s=24, fc="white", ec=SECONDARY, lw=0.85, zorder=3)
                axis.scatter(
                    gains[case, law, "mean"][a], y, s=57, marker="D", fc=c, ec="white", lw=0.8, zorder=4
                )
    fig.legend(
        [
            Line2D([], [], marker="o", ls="", mec=SECONDARY, mfc="white"),
            Line2D([], [], marker="D", ls="", mec=INK, mfc=INK),
        ],
        ["One held-out geographic block", "Equal mean of four blocks"],
        loc="lower left",
        frameon=False,
        ncol=2,
        bbox_to_anchor=(0.020, 0.009),
        handletextpad=0.28,
        columnspacing=1.4,
        labelcolor=INK,
        fontsize=10.3,
    )
    fig.text(
        0.535,
        0.039,
        "Positive values in the prediction panels favour the alternative.",
        size=10.1,
        color=SECONDARY,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contrast(args.source).savefig(args.output, dpi=165)


if __name__ == "__main__":
    main()
