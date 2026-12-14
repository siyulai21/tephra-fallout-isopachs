"""Borshchevo 5 wall and location sensitivity from verified archived quantiles."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from math import ceil, floor, isfinite, log10
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

INK = "#172e43"
MUTED = "#465d71"
GRID = "#dfe6eb"
WALL = "#a93922"
FIELDS = (("bed", "Bed reading", "#086977"), ("regional", "Regional field", "#5d4699"))
DISK = "continuous_disk"
PROBABILITIES = (.025, .5, .975)
SITES = ["nominal", *[f"{m}m-{k:02d}" for m in (500, 1000) for k in range(16)]]


def load(output):
    expected = json.loads((output/"receipt.json").read_text())["hashes"]["quantiles.csv"]
    path = output/"quantiles.csv"
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Changed Borshchevo quantiles")
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def values(rows):
    table = {}
    for r in rows:
        key = r["field"], r["site"], float(r["probability"])
        left, right = float(r["lower_cm"]), float(r["upper_cm"])
        if key in table or not 0. < left <= right or not isfinite(right) or (key[1] != DISK and left != right):
            raise ValueError("Duplicate or invalid quantile")
        table[key] = left, right
    if set(table) != {(field, site, p) for field, _, _ in FIELDS for site in SITES+[DISK] for p in PROBABILITIES}:
        raise ValueError("Incomplete location sensitivity")
    for field, _, _ in FIELDS:
        for p in PROBABILITIES:
            a, b = table[field, DISK, p]
            if any(not a <= table[field, site, p][0] <= b for site in SITES):
                raise ValueError("Quantile outside analytical location bounds")
        for site in SITES+[DISK]:
            for index in (0, 1):
                x, y, z = [table[field, site, p][index] for p in PROBABILITIES]
                if not x < y < z:
                    raise ValueError("Non-increasing thickness quantiles")
    return table


def draw(rows):
    table = values(rows)
    fig = plt.figure(figsize=(11.6, 8.2), facecolor="white")
    fig.text(.045, .94, "Borshchevo 5 and the held-out forecast", fontsize=20, color=INK, weight="bold")
    fig.text(.045, .897, "Campanian Ignimbrite   /   Geographic fold 3   /   Fixed training set of 130 readings",
             fontsize=11, color=MUTED)
    fig.text(.045, .832, "A    Thickness in centimetres", fontsize=13, weight="bold", color=INK)
    ax = fig.add_axes([.193, .59, .747, .186])
    low = min(table[field, DISK, .025][0] for field, _, _ in FIELDS)
    high = max(25., *(table[field, DISK, .975][1] for field, _, _ in FIELDS))
    x0, x1 = floor(log10(low/1.15)), ceil(log10(high*1.2))
    ax.set_xscale("log")
    ax.set_xlim(10.**x0, 10.**x1)
    ax.set_ylim(-.5, 1.73)
    ax.set_xticks([10.**i for i in range(x0, x1+1)],
                  [f"{10.**i:.{max(0,-i)}f}" for i in range(x0, x1+1)])
    ax.set_yticks([1, 0], [label for _, label, _ in FIELDS])
    ax.tick_params(axis="both", colors=INK, which="both", labelsize=10.5, length=0, pad=8)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=.85, color=GRID)
    ax.axvspan(5., 20., color="#f9e6da")
    ax.axvline(12., color=WALL, linewidth=1.8)
    ax.text(12., 1.77, "12 cm wall", color=WALL, ha="center", va="bottom", fontsize=10.5, weight="bold")
    for (field, _, color), y in zip(FIELDS, (1, 0), strict=True):
        left, centre, right = [table[field, "nominal", p][0] for p in PROBABILITIES]
        a, b = table[field, DISK, .025][0], table[field, DISK, .975][1]
        ax.hlines(y, a, b, color=color, lw=15, alpha=.19)
        ax.vlines((a, b), y-.11, y+.11, lw=1, color=color)
        ax.hlines(y, left, right, color=color, lw=4)
        ax.scatter(centre, y, color=color, s=80, edgecolor="white", lw=1.25, zorder=4)
        for value in (left, centre, right):
            label = f"{value:.7f}" if value < .0001 else f"{value:.3g}"
            ax.text(value, y+.22, label, fontsize=9.4, va="bottom", ha="center", color=color)
    fig.text(.045, .495, "Dots and dark bars show each median and central 95% interval at the reported location.",
             fontsize=10.5, color=INK)
    fig.text(.045, .46, "Pale bars enclose the intervals within 1 km. The shaded strip marks the reported usual 5–20 cm.",
             fontsize=10.5, color=INK)
    fig.text(.045, .395, "B    Change in the upper endpoint after moving the test site", fontsize=13,
             weight="bold", color=INK)
    changes = {}
    for field, _, _ in FIELDS:
        base = table[field, "nominal", .975][0]
        for m in (500, 1000):
            changes[field, m] = [100.*(table[field, f"{m}m-{k:02d}", .975][0]/base-1.) for k in range(16)]
    ymax = max(1.e-4, 1.15*max(abs(v) for y in changes.values() for v in y))
    for j, (field, name, color) in enumerate(FIELDS):
        bx = fig.add_axes([.095+.486*j, .15, .37, .16])
        bx.set_title(name, loc="left", color=color, fontsize=11, weight="bold", pad=9)
        bx.set_ylim(-ymax, ymax)
        bx.set_xlim(-8., 345.5)
        bx.set_xticks([45*i for i in range(8)], ["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
        bx.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
        bx.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}%"))
        bx.tick_params(axis="both", colors=INK, which="both", labelsize=9, length=0, pad=5)
        bx.spines[:].set_visible(False)
        bx.set_axisbelow(True)
        bx.grid(axis="both", lw=.8, color=GRID)
        bx.axhline(0, color=MUTED, lw=.9)
        for m in (500, 1000):
            bx.scatter([22.5*k for k in range(16)], changes[field, m], s=25 if m == 1000 else 44, linewidths=1.25,
                       facecolor=color if m == 1000 else "white", edgecolor=color, zorder=4)
    fig.text(.045, .065, "Bearings run clockwise from north. Open dots mark 0.5 km, filled dots 1 km.",
             fontsize=10.5, color=INK)
    fig.text(.045, .027, "Each point is a hypothetical position for the same wall. The two laws use the same posterior.",
             fontsize=9.8, color=MUTED)
    return fig


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory with the verified Borshchevo release")
    args = parser.parse_args()
    figure = draw(load(args.output))
    figure.savefig(args.output/"wall.png", dpi=180)
    plt.close(figure)
