"""Illustrate differences between designs for the same outer measurements."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

LABELS = {
    "mazama": "Mazama", "tambora": "Tambora", "aso-4": "Aso-4", "b-tm": "B-Tm",
    "ytt": "Youngest Toba Tuff", "minoan": "Minoan", "ilopango-tbj": "Ilopango TBJ",
    "sakurajima-satsuma": "Sakurajima Satsuma", "pinatubo-1991-layer-c": "Pinatubo Layer C",
    "sakurajima-anei": "Sakurajima An-ei", "sakurajima-bunmei": "Sakurajima Bunmei",
    "laacher-see": "Laacher See", "campanian-ignimbrite": "Campanian Ignimbrite",
    "aira-osumi": "Aira Ōsumi", "shikotsu-1": "Shikotsu", "cordon-caulle-2011": "Cordón Caulle",
    "toya": "Tōya", "el-chichon-1982": "El Chichón", "vesuvius-pollena-472": "Vesuvius Pollena",
    "fuji-1707": "Fuji Hōei", "mount-st-helens-1980": "Mount St. Helens", "taupo-232": "Taupō",
    "kikai-akahoya": "Kikai–Akahoya", "hudson-1991": "Hudson", "askja-1875": "Askja",
    **{f"mocho-{s}": f"Mocho {s.title()}" for s in ("pirehueico", "huilo", "enco", "neltume")},
}
INK = "#153046"
TEAL = "#007368"
OCHRE = "#b36218"


def plot(folder):
    data = pd.read_csv(folder / "outer-pairs.csv").sort_values("delta_nll", ascending=False)
    y = np.arange(len(data))
    fig, axes = plt.subplots(1, 3, figsize=(12.25, 11.3), sharey=True)
    fig.subplots_adjust(left=.231, right=.975, top=.813, bottom=.095, wspace=.16)
    fig.text(.027, .958, "Predicting the same outer sites from different training surveys",
             size=19, color=INK, weight="bold")
    fig.text(.027, .924, f"{data.measured.sum():,} measured beds across {len(data)} eruptions. "
             "Each panel compares the outer-distance holdout with geographic blocks.",
             size=11.25, color=INK)
    for i, txt in enumerate(("Mean nearest distance", "Negative log score", "95% interval coverage")):
        ax = axes[i]
        for row in y[1::2]:
            ax.axhspan(row - .5, row + .5, color="#f2f6f8", lw=0)
        ax.set_title(txt, fontsize=11.3, weight="bold", color=INK, pad=31)
        label = ("Ratio of mean distances", "Difference in log density loss", "Difference in percentage points")[i]
        ax.text(.5, 1.024, label, ha="center", va="bottom", transform=ax.transAxes,
                fontsize=9.2, color="#466576")
        xx = []
        for prefix in ("", "site_"):
            xx.append((
                np.log2(data[prefix+"nearest_km_distal"] / data[prefix+"nearest_km_geographic"]),
                data[prefix+"delta_nll"],
                100 * data[prefix+"delta_coverage95"],
            )[i])
        ticks, labels = (
            ([-2, -1, 0, 1, 2], ["¼×", "½×", "1×", "2×", "4×"]),
            ([-1.5, -.75, 0, .75, 1.5], ["−1.5", "−0.75", "0", "+0.75", "+1.5"]),
            ([-40, -20, 0, 20, 40], ["−40", "−20", "0", "+20", "+40"]),
        )[i]
        ax.set_xticks(ticks, labels)
        limit = (2.16, 1.7, 46)[i]
        ax.set_xlim(-limit, limit)
        ax.grid(axis="x", c="#c8d7dd", alpha=.72, lw=.65)
        ax.axvline(0, color="#7e939c", lw=1.1, zorder=1)
        ax.hlines(y, xx[0], xx[1], color="#7492a0", lw=1.2, zorder=2)
        ax.scatter(xx[1], y, s=60, facecolor="white", edgecolor=OCHRE, lw=1.5, zorder=3)
        ax.scatter(xx[0], y, s=19, edgecolor="none", color=TEAL, zorder=4)
        ax.set_ylim(len(y) - .5, -.5)
        ax.tick_params(axis="both", length=0, pad=6, labelcolor=INK, labelsize=9.4)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_yticks(y, [f"{LABELS[row.eruption]}   ({row.measured})" for row in data.itertuples()])
    fig.legend([
        Line2D([], [], marker="o", lw=0, color=TEAL, ms=6),
        Line2D([], [], marker="o", lw=0, markeredgecolor=OCHRE, markerfacecolor="white", markeredgewidth=1.5),
    ], ["Equal weight per populated geographic block", "Equal weight per measured bed"],
        loc="center left", bbox_to_anchor=(.017, .89), ncol=2, frameon=False, fontsize=10.5, labelcolor=INK)
    fig.text(.027, .038, "Counts in parentheses give matched beds. Differences are outer-distance minus geographic. "
             "A positive log-score difference indicates poorer prediction.", fontsize=9.5, color=INK)
    fig.savefig(folder / "outer-pairs.png", dpi=165, bbox_inches="tight", pad_inches=.17)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
