"""Render the two distance checks from their small public tables."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from benchmarks.aniakchak_1931 import AUDIT, read_csv

SOURCE = AUDIT / "reconstruction"
INK, SEA, LAND, ASH = "#173849", "#247A81", "#89C7B9", "#B6532A"


def draw(output):
    bands = {r["run"]: r for r in read_csv(SOURCE / "bands.csv") if r["order"] == "20"}
    shares = {(r["group"], r["beyond"]): r for r in read_csv(SOURCE / "draws.csv")}
    fig = plt.figure(figsize=(11.9, 5.25), facecolor="white")
    left, right = [fig.add_axes(b) for b in ((.157, .20, .355, .52), (.647, .20, .307, .52))]
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=INK, pad=8, labelsize=10)
        ax.grid(axis="x", color="#DFE8EA", lw=.8)
        ax.set_axisbelow(True)
    fig.text(.035, .902, "Aniakchak 1931    /    How much modeled fallout lies beyond the survey?",
             fontsize=16, color=INK, weight="bold")
    fig.text(.035, .797, "A    Median map after omitting incomplete beds", color=INK, fontsize=12, weight="bold")
    fig.text(.55, .797, "B    Fraction of each draw beyond a given radius", color=INK, fontsize=12, weight="bold")

    names = ("principal", "omit-inner", "omit-outer", "complete")
    left.set_yticks(range(4), ["All 37 sites", "Omit inner three", "Omit outer three", "Omit all six"])
    for i, name in enumerate(names):
        row = bands[name]
        start = 0.
        for field, color, text in (("within_complete", SEA, "0–11.05 km"),
                                   ("between_radii", LAND, "11.05–15.53 km"),
                                   ("beyond_principal", ASH, "Beyond 15.53 km")):
            mass = float(row[field])
            left.barh(i, mass, left=start, height=.56, color=color, label=text if i == 0 else None)
            start += mass
        left.text(start + .0016, i, f"{start:.4f}", va="center", fontsize=9.5, color=INK)
    left.set(ylim=(3.55, -.55), xlim=(0, .105), xticks=[0, .02, .04, .06, .08])
    left.set_xlabel("Integrated bulk volume (km³)", color=INK, labelpad=6)
    left.legend(loc="lower left", bbox_to_anchor=(-.35, -.36), ncol=3, fontsize=9.5,
                frameon=False, handlelength=1.1, columnspacing=1.4, labelcolor=INK)

    for i, key in enumerate(("survey_limit", "30_km", "300_km")):
        for offset, group, color, marker, title in (
                (-.13, "middle_10pct", SEA, "o", "Middle 10% by volume"),
                (.13, "upper_2.5pct", ASH, "D", "Largest 2.5%")):
            row = shares[group, key]
            y = i + offset
            bounds = [float(row[k + "_share"]) for k in ("q25", "q75")]
            right.plot(bounds, [y, y], lw=3, color=color, solid_capstyle="round")
            right.plot(float(row["median_share"]), y, marker, ms=7, mec="white", color=color,
                       label=title if i == 0 else None)
    right.set_yticks(range(3), ["15.53 km", "30 km", "300 km"])
    right.set(ylim=(2.5, -.5), xlim=(-.025, 1.025), xticks=[0, .25, .5, .75, 1])
    right.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.set_xlabel("Median and middle half of the fractions", color=INK, labelpad=6)
    right.legend(loc="lower left", bbox_to_anchor=(-.25, -.36), ncol=2, fontsize=9.5,
                 frameon=False, handlelength=1.2, labelcolor=INK)
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    draw(parser.parse_args().output)
