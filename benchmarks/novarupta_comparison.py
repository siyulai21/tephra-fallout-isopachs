"""Draw paired Novarupta predictions and distance contributions from the released CSVs."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from benchmarks.novarupta_sensitivity import AUDIT, BANDS

INK = "#173546"
SUB = "#496576"
PREDICTIONS = (
    ("withhold", "Principal rules", "#00796f", "o"),
    ("withhold-endpoints", "Add E and H", "#bf492d", "s"),
    ("withhold-endpoints-polar", "Add E and H, fixed mode", "#844477", "D"),
    ("withhold-no-minima", "Omit all minima", "#6a737c", "v"),
)
RUNS = {
    "principal": "Principal",
    "land": "Omit marine beds",
    "no-soils": "Omit soil profiles",
    "land-no-soils": "Omit both",
    "focus": "Add 7 cm core",
    "endpoints": "Add E and H",
    "endpoints-polar": "Add E and H, fixed mode",
}
COLOURS = ("#12455e", "#177579", "#57a396", "#a2c9b3", "#f3c276", "#c96540")


def predictions(ax, checks):
    ax.set_title("A   Four sections withheld together", loc="left")
    ax.text(0, 1.04, "Preserved sum and median prediction in cm", transform=ax.transAxes, color=SUB)
    held = checks.pivot(index="id", columns="run", values="predicted_cm")
    actual = checks.groupby("id").observed_cm.first()
    y = np.arange(len(held)) * 1.25
    ax.set_xscale("log")
    ax.set(yticks=y, yticklabels=held.index, xlim=(10, 1120), ylim=(y[-1] + .57, -.57))
    ticks = [10, 20, 50, 100, 200, 500, 1000]
    ax.set_xticks(ticks, labels=ticks)
    ax.minorticks_off()
    ax.hlines(y, held.min(axis=1), actual, colors="#cad6dc", lw=1.6)
    ax.scatter(actual, y, color=INK, s=80, marker="|", linewidths=3, zorder=4)
    for h, value in zip(y, actual, strict=True):
        ax.annotate(f"{value:g}", (value, h), (6, 0), textcoords="offset points",
                    va="center", weight="bold", fontsize=9)
    legend = [Line2D([], [], color=INK, marker="|", lw=0, markersize=10,
                     markeredgewidth=2.5, label="Preserved sum")]
    for index, (run, label, colour, marker) in enumerate(PREDICTIONS):
        points = ax.scatter(held[run], y + (index - 1.5) * .21, color=colour, s=42,
                            marker=marker, edgecolor="white", linewidth=.7, label=label, zorder=4)
        legend.append(points)
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(-.04, -.15),
              frameon=False, ncol=2, fontsize=9, handletextpad=.4, columnspacing=1.2)


def volumes(ax, summary):
    ax.set_title("B   Volume and area with all four retained", loc="left")
    ax.text(0, 1.04, "Bulk fallout by distance in km³", transform=ax.transAxes, color=SUB)
    ax.text(30, 1.04, "≥10 cm (km²)", ha="right", color=SUB, transform=ax.get_xaxis_transform())
    data = summary.loc[list(RUNS)]
    y = np.arange(len(data))
    ax.set(yticks=y, yticklabels=list(RUNS.values()), xlim=(0, 30), ylim=(len(y) - .45, -.55))
    ax.set_xticks(range(0, 26, 5))
    left = np.zeros(len(data))
    for band, colour in zip(BANDS, COLOURS, strict=True):
        widths = data[band + "_km3"].to_numpy()
        ax.barh(y, widths, left=left, height=.58, color=colour)
        left += widths
    ax.get_yticklabels()[0].set_weight("bold")
    for h, total, area in zip(y, data.km3, data.area_10_km2, strict=True):
        ax.text(total + .25, h, f"{total:.1f}", fontsize=9, weight="bold", va="center")
        ax.text(30, h, f"{area:,.0f}", va="center", ha="right", fontsize=9)
    labels = ["0–30", "30–100", "100–200", "200–300", "300–500", "Over 500"]
    handles = [Patch(color=c, label=t) for c, t in zip(COLOURS, labels, strict=True)]
    ax.legend(handles=handles, title="Equal-area radius (km)", title_fontsize=9,
              loc="upper left", bbox_to_anchor=(-.02, -.15), frameon=False,
              ncol=3, fontsize=9, handlelength=1.5)


def draw(path):
    with plt.rc_context({"font.family": "DejaVu Sans", "text.color": INK, "axes.titleweight": "bold",
                         "axes.titlepad": 36, "axes.titlecolor": INK, "xtick.color": SUB,
                         "ytick.color": INK}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(13.4, 6.3), gridspec_kw={"width_ratios": [4, 5]})
        fig.subplots_adjust(left=.055, bottom=.29, right=.975, top=.724, wspace=.43)
        fig.text(.055, .918, "Novarupta 1912   /   Which observations constrain the whole deposit?",
                 weight="bold", fontsize=18)
        for ax in (a, b):
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", lw=.7, color="#dfe8ec")
            ax.tick_params(length=0, pad=7, labelsize=9)
        predictions(a, pd.read_csv(AUDIT / "withheld.csv"))
        volumes(b, pd.read_csv(AUDIT / "sensitivity.csv", index_col="run"))
        fig.text(.055, .037, "E and H are selected ash horizons at 13 additional sites. "
                 "Fixed mode keeps the same directional model as the principal fit. "
                 "All comparisons use development data.", fontsize=9, color=SUB)
        fig.savefig(path, dpi=165)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=AUDIT / "comparison.png")
    draw(parser.parse_args().output)
