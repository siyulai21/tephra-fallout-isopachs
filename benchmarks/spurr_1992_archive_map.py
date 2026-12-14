"""Compare the Crater Peak photo descriptions with independent map placements."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.european_airfall import read_csv
from benchmarks.spurr_1992_archive import ARCHIVE, AUDIT, PHOTOS, cartesian, field_locations, project
from benchmarks.spurr_1992_figures import BLUE, GRAY, INK, RED, heading, point

GOLD = "#97610c"
GREEN = "#08664f"


def draw(target):
    origin = json.loads((AUDIT / "vent.json").read_text())["accepted_lonlat"]

    def xy(p):
        z = project(origin, p)/1000
        return z.real, z.imag

    table = {key: xy(p) for key, p in field_locations("station-positions.csv")}
    plate = {key: xy(p) for key, p in field_locations("plate-registration.csv")}
    placements = {(r["mark"], r["case"]): xy((float(r["lon"]), float(r["lat"])))
                  for r in read_csv(ARCHIVE / "placements.csv")}
    fig = plt.figure(figsize=(12.7, 7.85), facecolor="white")
    heading(fig, "Which sections could match the published photographs?",
            "The September map symbol lies near the described range and direction. The August symbol falls well short of 6.4 km.")
    for i, mark in enumerate("AS"):
        ax = fig.add_axes([.065+.475*i, .247, .428, .56])
        label = "August    16 cm over Redoubt ash" if mark == "A" else "September    17 cm on snow"
        ax.set_title(label, loc="left", weight="bold", color=INK, fontsize=12, pad=9)
        r, direction = PHOTOS[mark]
        arc = np.array([cartesian(d, r)/1000 for d in np.linspace(direction-22.5, direction+22.5, 160)])
        ax.plot(arc.real, arc.imag, color=GOLD, lw=3.7, alpha=.83, solid_capstyle="round")
        ax.set_aspect("equal")
        ax.set(xlim=(-.85, 11), ylim=(-4.75, 4.85) if not i else (-1.72, 7.88),
               xlabel="East of vent (km)")
        ax.set_xticks(np.arange(0, 11, 2))
        ax.set_ylabel("North of vent (km)")
        ax.set_axisbelow(True)
        ax.grid(True, color="#dbe3e3", lw=.6)
        ax.tick_params(colors=GRAY, labelsize=9)
        for border in ax.spines.values():
            border.set_color("#9fb2b7")
        point(ax, (0, 0), "Vent", (9, 20), INK, "P", 110)
        offsets = ({1: (-30, 9), 2: (-22, -22), 3: (-10, -21), 4: (-30, -23), 5: (18, -16),
                    6: (15, 15), 7: (-45, 7), 8: (-28, 20), 9: (2, 22), 10: (23, -10), 11: (8, 20)}
                   if not i else {1: (-25, 7), 2: (20, -15), 3: (13, -24), 4: (7, 20), 5: (10, 28)})
        for n, where in offsets.items():
            point(ax, table[f"CP92-{mark}-{n:02d}"], f"{mark}{n}", where, BLUE)
        for case in ("vent-summits", "peak-bar", "peak-summits"):
            ax.scatter(*placements[mark, case], s=57, c="white", edgecolors=RED, marker="D", lw=1.5, zorder=6)
        point(ax, placements[mark, "vent-bar"], f"Figure 4  {mark}", (19, 1) if not i else (18, -9),
              RED, "D", 75)
        if not i:
            point(ax, placements[mark, "CP5-annual"], "CP5", (18, -6), GREEN, "s", 68)
            ax.text(3.75, -3.39, "6.4 km east", color=GOLD, weight="bold")
        else:
            p, q = plate["CP92-S-03"], table["CP92-S-03"]
            ax.plot(*zip(p, q), color=INK, lw=1.4, ls="--")
            point(ax, p, "S3 inset", (3, -27), GRAY, "s", 54)
            ax.text(3.42, 7.06, "7.2 km northeast", color=GOLD, weight="bold")
    fig.text(.065, .15, "Gold arcs show the stated ranges across 45° compass sectors. Blue dots mark OFR 01-370 stations, including sites without depths.",
             color=INK, size=10)
    fig.text(.065, .108, "Red diamonds use Gardner and colleagues’ Figure 4. Filled marks use the vent and printed scale. Open marks vary the anchors.",
             color=INK, size=10)
    fig.text(.065, .06, "CP5 is a later annual layer. The S3 inset and table positions differ by 3.04 km. The arcs illustrate the captions in USGS Bulletin 2139, pp. 70–71.",
             color=GRAY, size=9.2)
    fig.savefig(target, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARCHIVE / "sections.png")
    draw(parser.parse_args().output)
