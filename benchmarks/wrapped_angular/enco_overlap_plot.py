"""Enco exceedance bounds from the common-event transfer, in percent."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


INK, MUTED = "#142B3B", "#496473"
INTERVAL, EXTENT, CUT = "#007873", "#8394A0", "#A54623"


def plot(folder, output):
    table = pd.read_csv(folder/"transfers.csv")
    data = table[(table.slug == "mocho-enco") & (table.direction == "q_to_p") & (table.subdivisions == 0)]
    np.testing.assert_array_equal(data.threshold_km3, [100., 1.e4, 1.e6, 1083210579581.27])
    lo, hi, simple = data[["old_target_lower", "best", "additive"]].to_numpy().T*100.
    decisions = np.where(lo > 2.5, "above", np.where(hi < 2.5, "at most", "unresolved"))
    np.testing.assert_array_equal(decisions, data.percentile_975)
    if not (np.all(0. <= lo) and np.all(lo <= hi) and np.all(hi <= simple) and np.max(simple) <= 12.):
        raise ValueError("Different probability bounds")
    fig, ax = plt.subplots(figsize=(11., 5.95))
    fig.subplots_adjust(left=.192, right=.777, top=.71, bottom=.232)
    fig.text(.043, .916, "Enco  /  Original transport model", fontsize=19, weight="bold", color=INK)
    fig.text(.043, .855, "Probability that a coherent field exceeds each volume. A ceiling below 2.5% places",
             color=MUTED, fontsize=12)
    fig.text(.043, .812, "the 97.5th percentile at or below that volume.", color=MUTED, fontsize=12)
    ax.set_xlim(-.12, 12.45)
    ax.set_ylim(-.46, 3.52)
    ax.set_xticks(np.arange(0., 12.1, 2.))
    ax.xaxis.set_major_formatter(PercentFormatter(100., decimals=0))
    ax.set_yticks([3, 2, 1, 0], ["100", "10,000", "1 million", "Earth volume"])
    ax.tick_params(axis="both", colors=INK, labelsize=11, length=0, pad=8)
    ax.grid(axis="x", color="#DFE5E9", lw=.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.axvline(2.5, ls=(0, (3, 2)), lw=1.65, color=CUT)
    ax.text(2.5, 3.76, "2.5%", ha="center", color=CUT, weight="bold", fontsize=11)
    fig.text(.043, .75, "Volume (km³)", color=MUTED, weight="bold", fontsize=11)
    fig.text(.787, .75, "Probability bounds", color=MUTED, weight="bold", fontsize=11)
    for i, (a, b, c) in enumerate(zip(lo, hi, simple, strict=True)):
        y = 3-i
        ax.plot([b, c], [y, y], color=EXTENT, lw=2, ls=(0, (2, 2)), zorder=2)
        ax.plot(c, y, marker="|", color=EXTENT, ms=15, mew=2, zorder=3)
        ax.plot([a, b], [y, y], color=INTERVAL, lw=6, marker="o", ms=8,
                solid_capstyle="round", zorder=4)
        ax.text(1.017, y, f"{np.floor(a*100)/100:.2f}% – {np.ceil(b*100)/100:.2f}%",
                transform=ax.get_yaxis_transform(), va="center", color=INK, fontsize=11.3)
    handles = [Line2D([], [], color=INTERVAL, marker="o", lw=5, label="Transferred interval"),
               Line2D([], [], color=EXTENT, marker="|", lw=2, ms=13, mew=2, ls=":",
                      label="Upper bound from adding total variation")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.036, .075), ncols=2,
               fontsize=11, frameon=False, labelcolor=INK, handlelength=3.)
    fig.text(.043, .039, "The earlier lower limits remain fixed. Percentages round outwards. Earth volume is about 1.08 trillion km³.",
             fontsize=10, color=MUTED)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.input, args.output)
