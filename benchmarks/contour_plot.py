"""Draw an explanatory profile comparison from the synthetic contour calculation."""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import numpy as np

from benchmarks import contour_error as study


def midpoint(interval):
    return float(sum(interval) / 2)


def profiles(r, models, m):
    """Thickness (cm) and cumulative volume as a percentage of the common volume."""
    rates = np.asarray(study.K)[:, None]
    y = (r / study.L) ** 2
    beta = float(study.BETA)
    x = 2 * y / (1 + np.sqrt(1 + 2 * beta * y))
    z = np.exp(-rates * x)
    basis = z * ((1 + beta * x) / rates + beta / rates**2)
    return models @ z * study.H, 100 * (1 - models @ basis / float(m))


def draw():
    f, a, b, _, m = study.fields()
    da, db = map(midpoint, study.comparisons(f, a, b, m))
    summary = list(study.boundaries(b))
    radii = [midpoint(row[1]) for row in summary]
    scores = [midpoint(row[3]) for row in summary]
    inside = midpoint(list(study.signed_bands(f, a, m))[-1])
    r = np.linspace(0, 180, 1801)
    curves, volumes = profiles(r, np.array([f, a, b], dtype=float), m)
    colors = ("#14283C", "#BC4721", "#007A74")
    gray = "#465A68"
    line = "#CCD6D8"
    bg = "#FFFFFF"
    style = ["solid", (0, (5.4, 2.7)), (0, (1.7, 1.9))]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.labelcolor": colors[0],
            "axes.titlecolor": colors[0],
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.axisbelow": True,
        }
    )
    fig = plt.figure(figsize=(13.8, 8.6), dpi=120, facecolor=bg)
    top = fig.add_axes([0.072, 0.48, 0.584, 0.316])
    bot = fig.add_axes([0.072, 0.12, 0.584, 0.245])

    def put(x, y, s, c=colors[0], size=11, **kwargs):
        return fig.text(x, y, s, fontsize=size, color=c, va="center", **kwargs)

    def rule(x0, x1, y, color=line, lw=0.8):
        fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure, color=color, lw=lw))

    put(
        0.035,
        0.948,
        f"Perfect overlap at three contours can hide a {da:.0%} redistribution",
        size=21,
        weight="bold",
    )
    put(
        0.036,
        0.896,
        f"Synthetic fallout profiles with a common vent, {study.H} cm peak and {5 * math.pi * float(m):.3f} km³ of material each",
        c=gray,
        size=12,
    )
    rule(0.036, 0.967, 0.855)
    for ax in (top, bot):
        ax.grid(axis="y", color="#DFE6E8", lw=0.75)
        ax.tick_params(axis="both", which="both", length=0, pad=8, labelsize=10)
        ax.set_xlim(0, 180)
        ax.xaxis.set_major_locator(FixedLocator(np.arange(0, 181, 30)))
        ax.axvspan(radii[-1], radii[0], facecolor="#EEF3F6", zorder=-3)
    top.tick_params(labelbottom=False)
    top.set_ylim(0.0039, 75)
    top.set_yscale("log", base=2)
    top.yaxis.set_major_locator(FixedLocator([0.008, 0.031, 0.125, 0.5, 1, 2, 4, 8, 32]))
    top.yaxis.set_major_formatter(
        FixedFormatter(["0.008", "0.031", "0.125", "0.5", "1", "2", "4", "8", "32"])
    )
    top.yaxis.set_minor_locator(NullLocator())
    top.set_title("Thickness in centimetres on a log scale", fontsize=12, loc="left", pad=10, weight="bold")
    for i, curve in enumerate(curves):
        top.plot(r, curve, color=colors[i], ls=style[i], lw=2.2 if i == 0 else 2.1, zorder=4 - i * 0.1)
        if i:
            bot.plot(r, volumes[i] - volumes[0], color=colors[i], ls=style[i], lw=2.5, zorder=4)
    for level, position in zip(study.T, radii):
        top.axhline(level, color="#90A2AC", lw=0.9)
        top.scatter(
            position, level, marker="o", s=46, edgecolor=colors[0], facecolor="white", linewidth=1.6, zorder=6
        )
    top.annotate(
        "Shared 1, 2 and 4 cm\nboundaries of F and A",
        (radii[0], 1),
        xytext=(87, 16),
        arrowprops=dict(arrowstyle="-", color=gray, lw=1.0, shrinkB=5),
        color=colors[0],
        fontsize=10.4,
        ha="left",
        va="center",
        bbox=dict(facecolor=bg, edgecolor="none", pad=2),
    )
    bot.set_title(
        "Excess volume inside each radius, as a share of the total",
        fontsize=12,
        loc="left",
        pad=10,
        weight="bold",
    )
    bot.set_ylim(-5, 26)
    bot.set_yticks([-5, 0, 5, 10, 15, 20, 25], ["−5%", "0%", "5%", "10%", "15%", "20%", "25%"])
    bot.axhline(0, color="#90A2AC", lw=1)
    bot.set_xlabel("Radius from the vent (km)", labelpad=13)
    bot.annotate(
        f"+{inside:.1%} inside {radii[-1]:.1f} km",
        (radii[-1], 100 * inside),
        xytext=(51, 23.75),
        arrowprops=dict(arrowstyle="-", color=colors[1], lw=1.0, shrinkB=3),
        color=colors[1],
        fontsize=10.2,
        weight="bold",
        va="center",
    )
    fig.add_artist(Line2D([0.688, 0.688], [0.103, 0.810], color=line, lw=0.8))
    for i, lab in enumerate(("Reference F", "Forecast A", "Forecast B")):
        y = 0.786 - i * 0.041
        fig.add_artist(
            Line2D([0.715, 0.765], [y, y], transform=fig.transFigure, color=colors[i], ls=style[i], lw=2.5)
        )
        put(0.782, y, lab, c=colors[i], size=11.5, weight="bold")
    put(0.716, 0.635, "Intersection over union", size=12, weight="bold")
    for lab, xx, col in [("Level", 0.716, gray), ("A", 0.879, colors[1]), ("B", 0.965, colors[2])]:
        put(xx, 0.591, lab, c=col, size=10, ha="left" if lab == "Level" else "right", weight="bold")
    rule(0.716, 0.967, 0.571)
    for j, (t, aa, bb) in enumerate([(f"{t} cm", "1.000", f"{q:.3f}") for t, q in zip(study.T, scores)]):
        yy = 0.543 - j * 0.043
        put(0.716, yy, t, c=colors[0])
        put(0.879, yy, aa, c=colors[1], ha="right")
        put(0.965, yy, bb, c=colors[2], ha="right")
    rule(0.716, 0.967, 0.428)
    put(0.716, 0.386, "Share of material misplaced", size=12, weight="bold")
    for i, val in [(1, da), (2, db)]:
        yy = 0.326 - (i - 1) * 0.054
        put(0.716, yy, "AB"[i - 1], c=colors[i], weight="bold")
        fig.add_artist(
            Line2D(
                [0.744, 0.744 + val * 0.67],
                [yy, yy],
                transform=fig.transFigure,
                color=colors[i],
                lw=10,
                solid_capstyle="butt",
            )
        )
        put(0.966, yy, f"{100 * val:.1f}%", c=colors[i], ha="right", weight="bold")
    put(
        0.716,
        0.185,
        f"A puts too much ash near the vent\nand too little beyond the 1 cm\ncontour. Its integrated error is\n{da / db:.2f} times B’s.",
        c=gray,
        size=10.6,
        linespacing=1.5,
    )
    rule(0.036, 0.967, 0.043)
    put(
        0.036,
        0.021,
        "Misplaced share equals the integrated absolute thickness difference divided by twice the common volume. The curves continue beyond 180 km.",
        c=gray,
        size=8.8,
    )

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New PNG path")
    args = parser.parse_args()
    with plt.rc_context():
        fig = draw()
        try:
            with args.output.open("xb") as png:
                fig.savefig(png, dpi=150, facecolor="white", format="png")
        finally:
            plt.close(fig)


if __name__ == "__main__":
    main()
