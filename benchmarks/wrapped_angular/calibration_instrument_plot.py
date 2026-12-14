"""Draw the saturation comparison using the checked score tables."""

import argparse
from pathlib import Path
import csv

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np

from .calibration_instrument_scores import STUDY, ARMS
from .calibration_instrument_replay import require
from .calibration_design import FIELDS, SEEDS

INK = "#132d3e"
MUTED = "#496371"
TEAL = "#08766b"
RUST = "#bd4821"
PURPLE = "#704d98"
WATER = "#296ca8"
SAND = "#d68929"


def plot(path, folder=STUDY):
    with (folder / "units.csv").open() as f:
        rows = list(csv.DictReader(f))
    d = {(x["shape"], int(x["seed"]), x["arm"]): x for x in rows}
    require(len(rows) == len(d) == 36, "One row per case")
    names = dict(single="Straight fan", fork="Fork", secondary="Second peak", diffuse="Diffuse")
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    ):
        fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 7.9))
        fig.subplots_adjust(left=0.22, right=0.976, bottom=0.159, top=0.753, wspace=0.12)
        fig.text(0.031, 0.93, "What changes when a sensor stops at 100 cm?", fontsize=22, weight="bold")
        fig.text(
            0.031,
            0.882,
            "Four artificial deposits   /   Three layouts per deposit   /   Same 96 sites and readings within each row",
            size=12,
            color=MUTED,
        )
        styles = {
            "capped": ("v", RUST, "Exact 100 cm"),
            "event": ("o", TEAL, "Lower bound"),
            "inspected": ("D", PURPLE, "Uncapped"),
        }
        a.set_title("A    Estimated volume ÷ known total", loc="left", pad=42, fontsize=13, weight="bold")
        b.set_title("B    Where the lower-bound fit errs", loc="left", pad=42, fontsize=13, weight="bold")
        a.legend(
            handles=[
                Line2D([], [], ls="", marker=m, color=c, label=label) for m, c, label in styles.values()
            ],
            ncol=3,
            loc="lower left",
            bbox_to_anchor=(-0.025, 1.005),
            borderaxespad=0,
            frameon=False,
            fontsize=10,
            handletextpad=0.2,
            columnspacing=1.0,
        )
        b.legend(
            handles=[
                Patch(color=WATER, label="Inside"),
                Patch(color=SAND, label="Outside"),
                Line2D([], [], color=INK, marker="o", ls="", label="Sum"),
            ],
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.005),
            borderaxespad=0,
            ncol=3,
            fontsize=10,
            frameon=False,
            handlelength=1.5,
        )
        a.set(xlim=(0.10, 1.42), xticks=np.arange(0.2, 1.41, 0.2))
        b.set(xlim=(-0.52, 0.52), xticks=np.arange(-0.5, 0.51, 0.25))
        b.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        for ax, ref in ((a, 1.0), (b, 0.0)):
            ax.set(yticks=[], ylim=(12.2, -0.65))
            ax.tick_params(axis="x", length=0, pad=7)
            ax.grid(axis="x", linewidth=0.8, color="#dbe4e8", zorder=-1)
            for j in (2.6, 5.8, 9):
                ax.axhline(j, color="#d4dfe2", lw=1)
            ax.axvline(ref, color=MUTED, lw=1.3, ls=(0, (3, 2)))
        for j, s in enumerate(FIELDS):
            a.text(
                -0.505,
                j * 3.2 + 1,
                names[s],
                transform=a.get_yaxis_transform(),
                va="center",
                fontsize=12,
                weight="bold",
            )
            for i, z in enumerate(SEEDS):
                y = 3.2 * j + i
                a.text(
                    -0.036,
                    y,
                    str(z),
                    ha="right",
                    va="center",
                    color=MUTED,
                    fontsize=10,
                    transform=a.get_yaxis_transform(),
                )
                q = {k: float(d[s, z, k]["ratio"]) for k in ARMS}
                a.plot([min(q.values()), max(q.values())], [y, y], lw=1.3, color="#9aafb9")
                for k, offset in zip(styles, [0.11, 0.0, -0.11], strict=True):
                    m, c, _ = styles[k]
                    a.scatter(
                        q[k],
                        y + offset,
                        s=56,
                        color=c,
                        edgecolors="white",
                        linewidths=0.8,
                        marker=m,
                        zorder=3,
                    )
                v = d[s, z, "event"]
                for label, color, offset in (("inside", WATER, -0.15), ("outside", SAND, 0.15)):
                    x = float(v[label + "_error_km3"]) / float(v["truth_km3"])
                    b.barh(y + offset, x, height=0.29, color=color, zorder=2)
                b.scatter(q["event"] - 1, y, s=40, color=INK, edgecolors="white", linewidths=0.75, zorder=3)
        a.set_xlabel("Median-map integral relative to truth", labelpad=9)
        b.set_xlabel("Signed error as a share of total volume", labelpad=9)
        fig.text(
            0.031,
            0.059,
            "Inside and outside refer to the radius of the farthest station. In the final row, the two regional errors almost cancel.",
            fontsize=11,
        )
        fig.text(
            0.031,
            0.03,
            "Row numbers identify layouts. The estimates integrate pointwise median thickness across the Earth.",
            fontsize=10,
            color=MUTED,
        )
        fig.savefig(path, dpi=160, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    plot(args.path)
