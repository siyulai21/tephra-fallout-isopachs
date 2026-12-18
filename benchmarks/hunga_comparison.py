"""Show which distances drive changes in Hunga's integrated median field."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from benchmarks.hunga import AUDIT, read_csv

BANDS = (("inside_50_km3", "0–50 km", "#37495f"),
         ("band_50_110_km3", "50–110 km", "#158479"),
         ("band_110_300_km3", "110–300 km", "#e6ac50"),
         ("beyond_300_km3", "Beyond 300 km", "#bd5539"))
ROWS = (
    ("principal", "No assigned depth", 9),
    ("regional-limit", "Below 1 mm*", 8),
    ("trace", "Exactly 0.1 mm", 7),
    ("caps", "No assigned depth", 4.85),
    ("caps-regional-limit", "Below 1 mm*", 3.85),
    ("caps-trace", "Exactly 0.1 mm", 2.85),
    ("land", "Land alone", .7),
    ("omit-tongatapu", "Omit Tongatapu", -.3),
    ("weak-117", "Lower HT117 minimum", -1.3),
)


def draw(path):
    values = {row["run"]: row for row in read_csv(AUDIT / "sensitivity.csv")}
    ink, muted = "#192e39", "#445e6b"
    fig, ax = plt.subplots(figsize=(10.7, 7.6))
    fig.subplots_adjust(left=.263, right=.952, top=.77, bottom=.166)
    fig.text(.055, .94, "Hunga   /   15 January 2022", color="#14695f", weight="bold", fontsize=12)
    fig.text(.055, .88, "A distant dusting changes the estimated volume", color=ink,
             weight="bold", fontsize=19)
    fig.text(.055, .837, "Bulk airfall in km³ from each median map, grouped by distance from the vent",
             color=muted, fontsize=11)
    fig.legend(handles=[Patch(color=color, label=label) for _, label, color in BANDS],
               loc="center left", bbox_to_anchor=(.046, .795), ncol=4, frameon=False,
               labelcolor=ink, handlelength=1.3)
    ax.set(xlim=(0, 2.77), ylim=(-1.93, 10.45))
    ax.set_axisbelow(True)
    ax.set_xticks(np.arange(0, 2.51, .5))
    ax.set_yticks([])
    ax.grid(axis="x", color="#d9e2e4", lw=.8)
    ax.tick_params(axis="x", length=0, pad=5, colors=muted)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for y, title in ((10, "Neiafu reading   /   Adopted sites"),
                     (5.85, "Neiafu reading   /   Add nine disputed marine caps"),
                     (1.7, "Other changes to the adopted sites   /   No Neiafu depth")):
        ax.text(-.303, y, title, transform=ax.get_yaxis_transform(), weight="bold",
                va="center", color=ink, backgroundcolor="white", fontsize=10.5)
    for key, label, y in ROWS:
        row = values[key]
        left = 0.
        for k, _, color in BANDS:
            width = float(row[k])
            ax.barh(y, width, left=left, height=.64, color=color)
            left += width
        if not np.isclose(left, float(row["km3"])):
            raise ValueError("Bands do not recover total")
        weight = "bold" if key == "principal" else "normal"
        ax.text(-.055, y, label, ha="right", va="center", color=ink, weight=weight)
        ax.text(left+.04, y, f"{left:.2f}", va="center", color=ink, weight=weight)
    fig.text(.055, .085, "The first bar uses 58 island sites and one western core. All lie between 57 and 100 km.",
             color=ink, fontsize=10.5)
    fig.text(.055, .048, "* The 1 mm limit was reported for the island group. Applying it to Neiafu is an exploratory test.",
             color=muted, fontsize=10)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
