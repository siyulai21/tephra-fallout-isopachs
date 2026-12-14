"""Display all archived bounded surveys after passing identity and probability controls."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from .calibration_archive_screen import verify
from .calibration_receipts import require

LABELS = {
    "aira-osumi": "Aira", "askja-1875": "Askja 1875", "aso-4": "Aso-4", "b-tm": "B-Tm",
    "campanian-ignimbrite": "Campanian Ignimbrite", "hudson-1991": "Hudson 1991",
    "ilopango-tbj": "Ilopango TBJ", "kikai-akahoya": "Kikai–Akahoya", "laacher-see": "Laacher See",
    "mazama": "Mazama", "minoan": "Minoan", "mocho-huilo": "Huilo", "mocho-neltume": "Neltume",
    "mocho-pirehueico": "Pirehueico", "pinatubo-1991-layer-c": "Pinatubo 1991, layer C",
    "sakurajima-anei": "Sakurajima An-ei", "sakurajima-bunmei": "Sakurajima Bunmei",
    "sakurajima-satsuma": "Sakurajima Satsuma", "shikotsu-1": "Shikotsu", "taupo-232": "Taupō",
    "toya": "Tōya", "ytt": "YTT",
}
INK = "#142f40"
JOINT = "#a63814"
ENVELOPE = "#006f72"
MARGINAL = "#715399"


def symbol(axis, x, y, color, marker, size=5., filled=True):
    axis.plot(x, y, linestyle="none", marker=marker, markersize=size, color=color,
              markerfacecolor=color if filled else "white", markeredgewidth=1.1, zorder=4)


def legend(color, marker, label, filled=True):
    return Line2D([], [], linestyle="none", marker=marker, color=color,
                  label=label, markerfacecolor=color if filled else "white", markersize=5.5)


def plot(folder):
    verify(folder)
    table = pd.read_csv(folder / "summary.csv")
    rows = table.loc[table.upper + table.intervals > 0].sort_values("estimated_loss", ascending=False)
    require(len(rows) == len(LABELS) and set(rows.survey) == set(LABELS), "Wrong survey edition")
    fig, (loss, size) = plt.subplots(1, 2, sharey=True, figsize=(12., 10.2))
    fig.subplots_adjust(left=.229, right=.97, top=.824, bottom=.125, wspace=.36)
    fig.text(.033, .945, "Probability lost at the first screening step", fontsize=19, weight="bold", color=INK)
    fig.text(.033, .905, "All 22 archived surveys with bounded observations. Counts beside names give upper limits and intervals.",
             color=INK, fontsize=11.4)
    fig.text(.033, .848, "Survey", fontsize=11.5, color=INK, weight="bold")
    fig.text(.207, .848, "n", fontsize=11.5, color=INK, ha="right", weight="bold")
    fig.text(.605, .848, "Est. ppm", fontsize=10.8, color=JOINT, ha="center", weight="bold")
    loss.set_title("Omitted probability (ppm)", fontsize=12., color=INK, weight="bold", pad=15)
    size.set_title("Components selected out of 225,792", fontsize=12., color=INK, weight="bold", pad=15)
    y = np.arange(len(rows))
    loss.set_ylim(len(rows)-.4, -.6)
    loss.set_yticks([])
    for ax in (loss, size):
        for j in y[::2]:
            ax.axhspan(j-.5, j+.5, facecolor="#f1f5f7", edgecolor="none", zorder=0)
        ax.grid(axis="x", color="#d1dae1", lw=.7)
        ax.tick_params(axis="x", labelsize=10., length=0., pad=6, colors=INK)
        ax.spines[:].set_visible(False)
        ax.xaxis.set_minor_locator(NullLocator())
    for i, row in enumerate(rows.itertuples()):
        loss.text(-.62, i, LABELS[row.survey], transform=loss.get_yaxis_transform(),
                  va="center", color=INK, fontsize=10.4)
        loss.text(-.071, i, str(int(row.upper+row.intervals)), transform=loss.get_yaxis_transform(),
                  va="center", ha="right", color=INK, fontsize=10.4)
        ppm = row.estimated_loss*1.e6
        label = f"{ppm:,.1f}" if ppm > 100 else f"{ppm:.3f}"
        loss.text(1.242, i, label, transform=loss.get_yaxis_transform(), va="center",
                  ha="right", color=JOINT, fontsize=9.8)
    lower = rows.lower_loss.to_numpy()*1.e6
    upper = rows.upper_loss.to_numpy()*1.e6
    estimate = rows.estimated_loss.to_numpy()*1.e6
    product = rows.screen_loss.to_numpy()*1.e6
    require(min(lower.min(), product.min()) > .6 and max(upper.max(), product.max()) < 2000.,
            "Probability limits outside the figure")
    loss.set_xscale("log")
    loss.set_xlim(.6, 2000.)
    loss.set_xticks([1, 10, 20, 100, 1000], ["1", "10", "20", "100", "1,000"])
    loss.xaxis.set_minor_locator(NullLocator())
    for level in (10, 20):
        loss.axvline(level, color="#647785", linestyle=(0, (3, 3)), lw=1., zorder=2.1)
    loss.hlines(y+.12, lower, upper, color=JOINT, lw=2.4, zorder=3)
    symbol(loss, estimate, y+.12, JOINT, "o", 4.3)
    symbol(loss, product, y-.12, INK, "o", 4.3, False)
    size.set_xscale("log")
    size.set_xlim(72., 300000.)
    size.set_xticks([100, 1000, 10000, 100000], ["100", "1,000", "10,000", "100,000"])
    size.xaxis.set_minor_locator(NullLocator())
    symbol(size, rows.selected, y-.23, INK, "o", 4.3, False)
    symbol(size, rows.envelope_selected, y, ENVELOPE, "D", 4.3)
    symbol(size, rows.marginal_bound_selected, y+.23, MARGINAL, "^", 4.5)
    symbols = [legend(INK, "o", "Product screen", False), legend(JOINT, "o", "Joint estimate and 95% range"),
               legend(ENVELOPE, "D", "Envelope rule"), legend(MARGINAL, "^", "Marginal bound")]
    fig.legend(handles=symbols, ncols=4, loc="lower left", bbox_to_anchor=(.023, .045), frameon=False,
               fontsize=10.2, handletextpad=.35, columnspacing=2.4)
    fig.text(.033, .023, "Lines mark 10 and 20 ppm. Simultaneous 95% ranges for simulation error are narrower than the plotted symbols.",
             color=INK, fontsize=9.8)
    fig.savefig(folder / "screening.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
