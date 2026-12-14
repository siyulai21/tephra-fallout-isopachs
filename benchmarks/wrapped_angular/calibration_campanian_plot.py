"""Show all 21 held-out distal measurements, retaining the provenance groups."""
from argparse import ArgumentParser
import csv
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.transforms import blended_transform_factory

from .calibration_campanian_join import run

INK, MUTED, LINE = "#142F43", "#456475", "#e3ebee"
HIGH, COVERED = "#ab3f19", "#086f78"
NAMES = {"P06-B5": "Borshchevo 5 · wall", "P06-K14": "Kostenki 14 · mean", "BSC_721": "Black Sea · core"}


def draw(rows):
    named = [r for r in rows if r["distal"] == "1" and r["trace"] == "named"]
    compiler = [r for r in rows if r["distal"] == "1" and r["trace"] == "compiler"]
    if len(named) != 3 or len(compiler) != 18 or any(int(r["low"]) for r in [*named, *compiler]):
        raise ValueError("This chart is specific to the historical 21-record diagnostic")
    order = sorted(named, key=lambda r: list(NAMES).index(r["evidence_id"])) + compiler
    fig, ax = plt.subplots(figsize=(10.2, 8.6))
    fig.subplots_adjust(left=.247, right=.915, top=.817, bottom=.14)
    fig.text(.048, .942, "Twenty of 21 distal readings exceed the upper endpoint",
             fontsize=16.5, weight="bold", color=INK)
    fig.text(.048, .899, "Campanian Ignimbrite   /   One geographic fold   /   Archived 95% bed intervals",
             fontsize=11, color=MUTED)
    fig.text(.048, .849, "Named records", fontsize=10.6, color=INK, weight="bold")
    fig.text(.915, .849, "Reading relative to interval", fontsize=10.1, color=MUTED, ha="right")
    yy = [0, 1, 2] + list(range(5, 23))
    ax.set_xlim(-7.65, 3.9)
    ax.set_ylim(22.65, -.62)
    ax.set_xticks(range(-7, 3))
    ax.set_yticks(yy, [NAMES.get(r["evidence_id"], r["evidence_id"]) for r in order])
    ax.tick_params(axis="both", colors=INK, labelsize=9.3, length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LINE, linewidth=.9)
    ax.axvline(0., color=MUTED, linewidth=1.1)
    ax.spines[:].set_visible(False)
    ax.axhspan(2.63, 4.37, color="white", zorder=2)
    ax.text(.048, 3.75, "Anonymous S2 entries", transform=blended_transform_factory(fig.transFigure, ax.transData),
            fontsize=10.6, weight="bold", color=INK, va="center")
    for y, r in zip(yy, order, strict=True):
        x = float(r["log_ratio"])
        above = int(r["high"])
        color = HIGH if above else COVERED
        ax.plot([0., x], [y, y], color=color, alpha=.47, lw=1.25)
        ax.scatter(x, y, marker="o" if above else "D", color=color, s=25, zorder=3)
        ax.text(3.85, y, "Above" if above else "Within", va="center", ha="right", color=color, fontsize=9.1)
    ax.set_xlabel("Natural log of forecast bed median divided by measurement", fontsize=10.5,
                  color=INK, labelpad=9, weight="bold")
    fig.text(.048, .03, "Negative values indicate a low forecast median. Interval status uses the full predictive distribution.",
             color=MUTED, fontsize=9.5)
    return fig


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output, verify=True)
    with (args.output / "crosswalk.csv").open(encoding="utf-8") as f:
        chart = draw(list(csv.DictReader(f)))
    chart.savefig(args.output / "distal.png", dpi=155)
    plt.close(chart)
