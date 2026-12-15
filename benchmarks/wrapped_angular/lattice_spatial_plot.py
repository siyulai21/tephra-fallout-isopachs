"""Illustrate how choosing a different loss at each shift can reverse the ranking."""

import argparse
from math import isqrt
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from . import lattice_smooth as smooth

INK = "#193349"
DIM = "#486274"
TEAL = "#066763"
RED = "#b33c1a"
PLUM = "#7a4580"


def example():
    groups, rows, coords, den = smooth.setup()
    qs = np.arange(0.25, 20.01, 0.25)
    ticks = [int(t * smooth.UNITS) for t in qs]
    (both, a, b), (coef, unit, heights) = smooth.split_curve(groups, rows, coords, den, ticks)
    h = 10 * smooth.UNITS
    scale = isqrt(den)
    if scale * scale != den:
        raise ValueError("Distance denominator")
    p = np.array([[z / scale for z in coords[k]] for k in coef])
    value = np.array([n / unit for n in coef.values()])
    sources = p[value > 0]
    alpha = np.array([float(x) for x in heights[h]])
    if len(sources) != len(alpha):
        raise ValueError("Source order")

    def penalty(x, y):
        extra = np.zeros_like(x)
        for (x0, y0), a0 in zip(sources, alpha, strict=True):
            extra = np.maximum(extra, a0 - np.hypot(x - x0, y - y0) / 10)
        return 1 + extra

    mapped = value @ penalty(*p.T)
    if abs(mapped - float(both[h].lower)) > 1.0e-6:
        raise ValueError("Wrong cost map")
    joint = np.array([float(both[i].lower) for i in ticks])
    alone = np.array([float(smooth.separate(a[i], b[i]).lower) for i in ticks])
    print("Map points", len(p), "bounds", p.min(axis=0), p.max(axis=0), "km. Weighted change", mapped)
    return p, value, penalty, qs, joint, alone


def draw(path):
    xy, change, penalty, h, pair, split = example()
    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": DIM,
            "ytick.color": DIM,
        }
    )
    fig = plt.figure(figsize=(13.8, 7.8), facecolor="white")
    fig.text(0.054, 0.919, "One spatial penalty or a different one for each grid?", weight="bold", size=21)
    fig.text(
        0.054,
        0.86,
        "Artificial 32 cm footprints     /     Saturation event versus capped point     /     Same case weights in both panels",
        color=DIM,
        size=12,
    )
    left, right = fig.add_axes([0.07, 0.21, 0.39, 0.52]), fig.add_axes([0.573, 0.21, 0.39, 0.52])
    for ax in (left, right):
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(color="#d8e3e7", lw=0.8, zorder=1)
    fig.text(0.054, 0.78, "A     One feasible map at 10 km", size=14, weight="bold")
    fig.text(0.55, 0.78, "B     Largest change in weighted error", size=14, weight="bold")
    mid = (xy.max(axis=0) + xy.min(axis=0)) / 2
    span = np.maximum(np.ptp(xy, axis=0) + 30, 100)
    width = max(span[0], 1.26 * span[1])
    x = np.linspace(mid[0] - width / 2, mid[0] + width / 2, 720)
    y = np.linspace(mid[1] - width / 2 / 1.26, mid[1] + width / 2 / 1.26, 570)
    color = LinearSegmentedColormap.from_list("cost", ["#f2f6f7", "#f0c360", "#da9127"])
    dx, dy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    layer = left.imshow(
        penalty(*np.meshgrid(x, y)),
        extent=(x.min() - dx, x.max() + dx, y.min() - dy, y.max() + dy),
        origin="lower",
        vmin=1,
        vmax=2,
        cmap=color,
        interpolation="bilinear",
    )
    for sign, c in [(1, RED), (-1, TEAL)]:
        keep = change * sign > 0
        left.scatter(*xy[keep].T, c=c, edgecolors="white", linewidth=0.5, s=abs(change[keep]) * 3.2, zorder=3)
    left.scatter([0], [0], marker="*", s=120, c=INK, ec="white", lw=0.6, zorder=4)
    left.set(
        xlim=(x.min(), x.max()),
        ylim=(y.min(), y.max()),
        xlabel="Projected east (km)",
        ylabel="Projected north (km)",
    )
    fig.text(0.065, 0.085, "More error", color=RED, weight="bold")
    fig.text(0.165, 0.085, "Less error", color=TEAL, weight="bold")
    fig.text(0.274, 0.085, "Cost", color=DIM)
    bar = fig.colorbar(layer, cax=fig.add_axes([0.318, 0.087, 0.117, 0.017]), orientation="horizontal")
    bar.outline.set_visible(False)
    bar.set_ticks([1, 1.5, 2])
    bar.ax.tick_params(length=0, labelsize=10)
    right.axhline(0, color=DIM, lw=1)
    right.axvline(10, color=DIM, lw=1, linestyle=":")
    right.plot(h, split, label="A different map for each grid", c=PLUM, lw=2.3, ls="--")
    right.plot(h, pair, label="One shared map", c=TEAL, lw=2.7)
    right.legend(
        frameon=True,
        framealpha=1,
        facecolor="white",
        edgecolor="none",
        loc="lower left",
        fontsize=10.8,
        handlelength=3,
    )
    for curve, c, direction in [(split, PLUM, 1), (pair, TEAL, -1)]:
        here = curve[h == 10][0]
        right.scatter([10], [here], color=c, s=70, ec="white", zorder=4)
        right.annotate(
            f"{here:+.2f} km²".replace("-", "−"),
            (10, here),
            xytext=(10 * direction, 8 * direction),
            ha="left" if direction > 0 else "right",
            textcoords="offset points",
            va="bottom" if direction > 0 else "top",
            weight="bold",
            color=c,
        )
    right.set(
        xlabel="Distance needed to raise the cost from 1 to 2 (km)",
        ylabel="Change in equivalent error area (km²)",
        xlim=(0, 20),
        xticks=[0, 5, 10, 15, 20],
    )
    right.set_ylim(bottom=min(-55, min(pair) - 6), top=42)
    fig.text(0.563, 0.085, "Negative values favour fitting the saturation event.", color=DIM, size=11)
    with path.open("xb") as out:
        fig.savefig(out, dpi=160, format="png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Unused PNG path")
    draw(parser.parse_args().path)
