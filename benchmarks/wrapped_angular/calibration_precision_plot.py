"""Display simulation precision on the same relative scale for all three volume quantiles."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from .calibration_receipts import require
from .enco_draws import LABELS

NAMES = {
    "aira-osumi": "Aira, Ōsumi", "askja-1875": "Askja 1875", "aso-4": "Aso-4", "b-tm": "B-Tm",
    "campanian-ignimbrite": "Campanian Ignimbrite", "cordon-caulle-2011": "Cordón Caulle 2011",
    "el-chichon-1982": "El Chichón 1982", "fuji-1707": "Fuji 1707", "hudson-1991": "Hudson 1991",
    "ilopango-tbj": "Ilopango TBJ", "kikai-akahoya": "Kikai–Akahoya", "laacher-see": "Laacher See",
    "mazama": "Mazama", "minoan": "Minoan", "mocho-enco": "Mocho, Enco",
    "mocho-huilo": "Mocho, Huilo", "mocho-neltume": "Mocho, Neltume", "mocho-pirehueico": "Mocho, Pirehueico",
    "mount-st-helens-1980": "Mount St. Helens 1980", "pinatubo-1991-layer-c": "Pinatubo 1991, layer C",
    "sakurajima-anei": "Sakurajima An-ei", "sakurajima-bunmei": "Sakurajima Bunmei",
    "sakurajima-satsuma": "Sakurajima Satsuma", "shikotsu-1": "Shikotsu-1", "tambora": "Tambora",
    "taupo-232": "Taupō", "toya": "Tōya", "vesuvius-pollena-472": "Vesuvius, Pollena", "ytt": "YTT",
}


def figure(folder):
    data = pd.read_csv(folder / "quantiles.csv")
    order = data.loc[data.endpoint == "upper"].sort_values("factor", ascending=False).survey
    require(set(order) == set(NAMES) and len(order) == len(NAMES), "Unexpected reference edition")
    y = np.arange(len(order))
    ink, accent, light, warning = "#192c40", "#007675", "#92abb6", "#ac4916"
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 11.9), sharey=True)
    fig.subplots_adjust(top=.865, left=.30, right=.978, wspace=.09, bottom=.097)
    fig.text(.035, .953, "Monte Carlo precision of conditional volume quantiles",
             fontsize=18, weight="bold", color=ink)
    fig.text(.035, .923, "95% sampling ranges relative to the archived estimates, with the posterior and spatial grid fixed",
             fontsize=11.2, color=ink)
    fig.text(.035, .88, "Survey", color=ink, weight="bold", fontsize=10.5)
    fig.text(.279, .88, "Draws", color=ink, weight="bold", fontsize=10.5, ha="right")
    titles = ("2.5th percentile", "Median", "97.5th percentile")
    for i, (ax, endpoint, title) in enumerate(zip(axes, LABELS, titles, strict=True)):
        rows = data.loc[data.endpoint == endpoint].set_index("survey").loc[order]
        ax.set_title(title, color=ink, weight="bold", fontsize=11, pad=13)
        ax.set_xscale("log")
        ax.set_xlim(.64, 1.56)
        ax.set_ylim(len(y)-.45, -.55)
        ax.set_xticks([.7, .85, 1., 1.2, 1.45], ["0.70", "0.85", "1", "1.20", "1.45"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, labelsize=9, colors=ink, pad=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e3e9ec", lw=.7)
        ax.axvline(1., color="#657886", lw=.9, zorder=1)
        for j in y[::2]:
            ax.axhspan(j-.5, j+.5, color="#f3f7f8", zorder=0)
        for prefix, color, width in (("simultaneous_", light, 2.3), ("", accent, 5.7)):
            left = rows[prefix+"lower_km3"] / rows.reported_km3
            right = rows[prefix+"upper_km3"] / rows.reported_km3
            require(left.min() > .64 and right.max() < 1.56, "Truncated precision range")
            ax.hlines(y, left, right, lw=width, color=color, zorder=2)
        if i == 0:
            for j, row in enumerate(rows.itertuples()):
                name = NAMES[row.Index] + ("" if row.draw_checks_passed else " *")
                color = ink if row.draw_checks_passed else warning
                for x, label, alignment in ((.035, name, "left"), (.279, f"{row.draws:,}", "right")):
                    fig.text(x, ax.transData.transform((1., j))[1]/fig.bbox.height, label, fontsize=9.8,
                             color=color, ha=alignment, va="center")
    handles = [Line2D([], [], lw=5.7, color=accent), Line2D([], [], lw=2.3, color=light)]
    fig.legend(handles, ["Three quantiles in one survey", "All 87 quantiles together"],
               loc="lower left", bbox_to_anchor=(.025, .027), ncols=2, frameon=False, fontsize=10)
    fig.text(.035, .014, "* Original draw checks failed. The ranges account for all five possible stopping budgets.",
             fontsize=9.5, color=warning)
    fig.savefig(folder / "precision.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    figure(parser.parse_args().folder)
