"""Plot sensitivity of the artificial experiment to priorities and weights."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np

from . import lattice_loss as calc

INK = "#162f40"
BLUE = "#226587"
GOLD = "#b34022"
GRAY = "#506775"
GREEN = "#00665e"


def draw(path):
    scores = calc.read()
    tables = calc.designs()
    changes = []
    for seeds in list(calc.SEEDS.values())[1:]:
        v = [calc.aggregate(scores, "capped", 1, seeds, (b,))[0] for b in calc.BLOCKS]
        changes.append(calc.scores_of_tables(v, tables))
    x, y = 100 * np.array(changes, float)
    i = tables.index((1,) * 12)
    lines = [
        row for seeds in calc.fresh_pairs() for row in calc.share_lines(scores, "capped", 32, seeds, tables)
    ]
    price = np.linspace(0, 8, 401)
    fp, fn = np.array(lines, float).T
    delta = fn[:, None] + fp[:, None] * price
    cutoff = calc.wins(lines)[2]
    _, _, p, n = calc.aggregate(scores, "capped", 32, calc.SEEDS["lattice8192"])

    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 6.5))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.735, bottom=0.20, wspace=0.25)
    fig.text(0.043, 0.92, "When does treating saturation as a lower bound help?", fontsize=20, weight="bold")
    fig.text(
        0.043,
        0.855,
        "Simulated surveys    /    Change from fitting a point at 100 cm    /    Four deposits, three survey layouts",
        fontsize=12,
        color=GRAY,
    )
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(color="#e3eaed", lw=0.8)
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.axhline(0, color=GRAY, lw=1)
    a.set_title(
        "1 cm    ·    Mean overlap by case allocation", loc="left", pad=14, weight="bold", fontsize=13
    )
    a.set(
        xlim=(-5.6, 0.7),
        ylim=(-5.15, 0.8),
        xlabel="2,048 points    /    percentage point change",
        ylabel="8,192 points    /    percentage point change",
    )
    a.axvline(0, color=GRAY, lw=1)
    m = (x > 0) & (y > 0)
    a.scatter(x[~m], y[~m], color=BLUE, s=17, alpha=0.57, edgecolors="none", zorder=3)
    a.scatter(x[m], y[m], color=GOLD, s=37, edgecolors="white", lw=0.5, zorder=5)
    a.scatter(x[i], y[i], color=INK, s=90, marker="D", ec="white", zorder=4)
    a.annotate(
        "Equal weights",
        (x[i], y[i]),
        (-1.25, -2.82),
        ha="center",
        fontsize=11,
        color=INK,
        arrowprops=dict(arrowstyle="-", color=INK, shrinkB=8),
    )
    a.annotate(
        f"{m.sum()} of {len(tables)} tables improve\nboth resolution means",
        (0.10, 0.18),
        (-5.46, -0.85),
        ha="left",
        va="center",
        fontsize=11,
        weight="bold",
        color=GOLD,
        arrowprops=dict(arrowstyle="-", color=GOLD, shrinkB=13),
    )
    b.set_title("32 cm    ·    Cost of extra and missed area", loc="left", pad=14, weight="bold", fontsize=13)
    b.set(
        xlim=(0, 8),
        ylim=(-2350, 3130),
        xlabel="Cost of extra area relative to missed area",
        ylabel="Change in area cost  /  km² at unit miss cost",
    )
    b.fill_between(price, delta.min(0), delta.max(0), color="#c8dedc", alpha=0.84, linewidth=0)
    b.plot(price, delta.max(0), lw=1.2, color=GREEN)
    b.plot(price, delta.min(0), lw=1.2, color=GREEN)
    b.plot(price, float(n) + float(p) * price, color=INK, lw=2.4)
    for z, c, offset in [(float(cutoff), GREEN, (-32, 30)), (float(-n / p), INK, (9, -28))]:
        b.scatter(z, 0, s=58, color=c, ec="white", zorder=5)
        b.annotate(
            f"{z:.2f}",
            (z, 0),
            offset,
            textcoords="offset points",
            ha="center",
            color=c,
            weight="bold",
            arrowprops=dict(arrowstyle="-", color=c),
        )
    b.text(0.35, 2390, "Higher cost", color=GRAY, weight="bold")
    b.text(5, -1720, "Lower cost", color=GREEN, weight="bold")
    b.text(00.2, -1790, "Equal weights at 8,192 points", color=INK, fontsize=10)
    b.annotate("", (1, -1210), (1, -1550), arrowprops=dict(arrowstyle="-", color=INK))
    fig.text(
        0.043,
        0.053,
        "Each table keeps the same shape and layout frequencies. The band spans those weights and all eight new pairs of grids.",
        fontsize=11,
        color=GRAY,
    )
    fig.savefig(path, dpi=160, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh file")
    draw(args.output)


if __name__ == "__main__":
    main()
