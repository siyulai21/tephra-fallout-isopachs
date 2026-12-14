"""Plot the difference between locating a symbol and identifying a source."""

import argparse
import csv
import io
import json
import math
from pathlib import Path

from matplotlib.figure import Figure

from benchmarks.pacific_opening_relief import AUDIT, GEOD, markers, tables

INK = "#183341"
SOFT = "#4d6370"
OCHRE = "#a6481c"
TEAL = "#00796f"
BLUE = "#36629c"


def source_geometry():
    computed = tables(json.loads((AUDIT / "alignment.json").read_bytes()))
    if any((AUDIT / name).read_bytes() != v for name, v in computed.items()):
        raise ValueError("Check archived map and position estimates")
    fits = list(csv.DictReader(io.StringIO(computed["fits.csv"].decode())))
    center = tuple(float(fits[1][k]) for k in ("longitude", "latitude"))

    def project(point):
        azimuth, _, dist = GEOD.inv(*center, *point)
        a = math.radians(azimuth)
        return dist * math.sin(a), dist * math.cos(a)

    alternatives = {}
    for r in fits:
        key = r["region"] if r["region"] != "all" else r["geometry"]
        alternatives[key] = project((float(r["longitude"]), float(r["latitude"])))
    reference = markers()[1]
    alternatives["GSI"] = project(reference["opening"])
    craters = {k: project(reference[k]) for k in ("I", "II", "III")}
    return craters, alternatives


def plot(target):
    craters, points = source_geometry()
    fig = Figure(figsize=(11.5, 6.6), facecolor="white")
    left, right = fig.subplots(ncols=2)
    fig.subplots_adjust(left=0.085, right=0.976, bottom=0.215, top=0.795, wspace=0.24)
    fig.text(
        0.054,
        0.933,
        "Fuji 1707   /   Where did the opening fallout start?",
        fontsize=20,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.054,
        0.876,
        "Two relief models locate the published star 4.7 m apart. The closest crater centre is 224 m away.",
        fontsize=12,
        color=SOFT,
    )
    for ax, label, limit, ticks in [
        (left, "Alternative source locations", 800, [-600, -300, 0, 300, 600]),
        (right, "Location of one map symbol", 11.5, [-10, -5, 0, 5, 10]),
    ]:
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xticks=ticks, yticks=ticks)
        ax.set_aspect("equal")
        ax.set_title(label, color=INK, pad=11, fontsize=13, loc="left", weight="bold")
        ax.set_ylabel("Northward offset (m)", color=SOFT)
        ax.set_xlabel("Eastward offset (m)", color=SOFT)
        ax.set_axisbelow(True)
        ax.set_facecolor("#f6f9fa")
        for s in ax.spines.values():
            s.set_color("#cfdbdf")
        ax.grid(color="#dae4e7", linewidth=0.75)
        ax.tick_params(colors=SOFT, labelsize=9, length=0, pad=6)
    for k, (x, y) in craters.items():
        left.plot([x, 0], [y, 0], color="#9dafb8", lw=1.1, ls="--")
        left.scatter(x, y, s=64, c=INK, zorder=4)
        left.annotate(
            f"Crater {k}  ·  {math.hypot(x, y):.0f} m",
            (x, y),
            xytext=(9, 2),
            textcoords="offset points",
            va="center",
            fontsize=10,
            color=INK,
        )
    left.scatter(0, 0, s=205, marker="*", color=TEAL, zorder=5)
    left.annotate(
        "Proposed opening",
        (0, 0),
        xytext=(10, 4),
        textcoords="offset points",
        fontsize=10,
        color=TEAL,
        weight="bold",
    )
    offsets = {
        "north": (8, 0),
        "centre": (9, 5),
        "south": (8, -6),
        "east": (-12, -15),
        "west": (8, 0),
        "exterior": (-12, -29),
        "similarity": (11, -17),
        "GSI": (-12, 6),
        "affine": (19, 15),
        "translation": (3, 20),
    }
    for name, (x, y) in points.items():
        dx, dy = offsets[name]
        main = name in ("similarity", "GSI")
        other = name in ("translation", "affine")
        marker = "*" if name == "similarity" else ("D" if name == "GSI" else ("s" if other else "o"))
        c = TEAL if name == "similarity" else OCHRE if name == "GSI" else INK if other else BLUE
        label = {"similarity": "GLO-30", "GSI": "GSI"}.get(name, name.capitalize())
        right.scatter(
            x,
            y,
            marker=marker,
            color=c,
            s=130 if name == "similarity" else (56 if main else 34),
            edgecolors="white",
            linewidths=0.55,
            zorder=4,
        )
        arrow = dict(arrowstyle="-", lw=0.7, color=c, shrinkB=3, shrinkA=1) if abs(dy) > 10 or main else None
        right.annotate(
            label,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            va="center",
            ha="left" if dx > 0 else "right",
            fontsize=9.5,
            color=c,
            weight="bold" if main else "normal",
            arrowprops=arrow,
        )
    fig.text(
        0.054,
        0.086,
        "Both origins mark the GLO-30 similarity fit. Blue circles show regional refits. The panel scales differ.",
        fontsize=10,
        color=SOFT,
    )
    fig.text(
        0.054,
        0.045,
        "Baba et al. (2022), Fig. 1c   ·   GSJ Report 777   ·   GSI   ·   Copernicus WorldDEM™-30   ·   WGS84",
        fontsize=9,
        color=SOFT,
    )
    fig.savefig(target, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot(parser.parse_args().output)
