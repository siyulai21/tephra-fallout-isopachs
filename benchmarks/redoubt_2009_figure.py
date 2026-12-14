"""Plot field support and an exploratory graphical challenge from the Redoubt audit."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.redoubt_2009 import ROOT, hut_widths, strips, table

INK, BLUE, COPPER, STEEL = "#112c43", "#076185", "#9a4918", "#455f71"
MINT, GRID = "#087a64", "#d5e0e3"


def layout(size, title, subtitle):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(.048, .922, title, fontsize=20, fontweight="bold", color=INK)
    fig.text(.048, .866, subtitle, fontsize=11.5, color=STEEL)
    return fig


def style(ax):
    ax.set_axisbelow(True)
    ax.tick_params(color=STEEL, labelcolor=STEEL, labelsize=10, length=3)
    ax.grid(color=GRID, linewidth=.65)
    for key, spine in ax.spines.items():
        spine.set_color(GRID)
        spine.set_visible(key not in ("right", "top"))


def support(filename):
    groups = {r["package"]: r for r in table("package-summary")}
    total = groups["all"]
    fig = layout((13, 7.6), "How many Redoubt sites record a bed thickness?",
                 f'The 2009 survey has {total["loads"]} loadings at {total["load_locations"]} positions. '
                 f'Only {total["note_locations"]} positions have even a possible depth in the field notes.')
    ax = fig.add_axes([.105, .247, .34, .505])
    style(ax)
    ax.set_title("A    Positions by event or package", fontsize=12, loc="left", color=INK, pad=29, weight="bold")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 56)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    order = ["2-4", "5", "6", "7-8", "9-18", "19", "8, 19"]
    ax.set_yticks(range(len(order)), [p.replace("-", "–") for p in order])
    ax.set_ylim(len(order)-.44, -.54)
    for label, field, displacement, color in (
        ("Mass per area", "load_locations", -.15, BLUE),
        ("Possible depth", "note_locations", .15, COPPER),
    ):
        widths = [int(groups[p][field]) for p in order]
        coords = np.arange(len(order))+displacement
        ax.barh(coords, widths, .23, color=color, label=label)
        for y, w in zip(coords, widths):
            ax.text(w+1, y, str(w), fontsize=9, va="center", weight="bold", color=color)
    ax.legend(loc="lower left", bbox_to_anchor=(-.015, 1.001), frameon=False, fontsize=9,
              ncols=2, labelcolor=STEEL, handlelength=1.4, borderaxespad=0)
    ax.set_xlabel("Distinct reported positions", color=INK, labelpad=8)
    ax = fig.add_axes([.574, .247, .38, .505])
    style(ax)
    ax.set_title("B    Event 5, paired dimensions and loads", fontsize=12, loc="left", color=INK, pad=29, weight="bold")
    ax.text(.01, 1.018, "Bars show recorded width ranges. Both axes use logarithms.",
            transform=ax.transAxes, fontsize=9.1, color=STEEL)
    ax.set(xscale="log", yscale="log", xlim=(.75, 92), ylim=(3, 9200))
    ax.minorticks_off()
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.set_yticks([5, 10, 30, 100, 300, 1000, 3000], ["5", "10", "30", "100", "300", "1,000", "3,000"])
    ax.set_xlabel("Reported thickness of layer or zone (mm)", color=INK, labelpad=8)
    ax.set_ylabel("Mass per area (g/m²)", color=INK, labelpad=7)
    for r in table("depth-check"):
        if r["package"] != "5" or not r["ratio_low"]:
            continue
        x = float(r["first_mm"])
        right = float(r["second_mm"] or x)
        y = int(r["mass_g_m2"])
        c, mark = {"D02": (MINT, "o"), "D20": (COPPER, "s"),
                   "D24": (BLUE, "D")}.get(r["key"], (STEEL, "o"))
        if right != x:
            ax.plot([x, right], [y, y], lw=2.4, color=c)
            ax.scatter([x, right], [y, y], s=50, c=c, marker="|", lw=1.8)
        else:
            ax.scatter(x, y, s=50 if c == STEEL else 22, marker=mark,
                       facecolors="white" if c == STEEL else c, edgecolors=c, linewidths=1.35)
    for x, y, label, c, offset in (
        (1.18, 141, "Probable primary bed", MINT, (-10, 11)),
        (2, 6, "Low loading at 14 camp", BLUE, (10, -3)),
        (5, 3800, "Three records\nat 5 mm", COPPER, (11, 0)),
        (40, 1701, "Ash in snow", STEEL, (-52, -21)),
        (10, 30, "Dispersed material", STEEL, (-30, -24)),
    ):
        ax.annotate(label, xy=(x, y), xytext=offset, textcoords="offset points", fontsize=9.3,
                    fontweight="bold", color=c)
    fig.text(.048, .118, "A    Selected packages overlap geographically. A depth note can describe altered material, several events or clasts.",
             color=INK, fontsize=10.1)
    fig.text(.048, .079, "B    Gray marks indicate dispersed material or loss of original structure. One loading across two zones is omitted.",
             color=INK, fontsize=10.1)
    fig.text(.048, .037, "Source   Schaefer and Wallace (2012), Alaska DGGS MP 143. Counts and field classifications by this project.",
             color=STEEL, fontsize=9.3)
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def photograph(filename):
    fig = layout((13, 6.05), "How wide is the lowest dark band at Juergen’s Hut?",
                 "On April 21, the apparent width in one snow pit varied with the slice and with the brightness threshold.")
    readings = hut_widths()
    for i, (x, y, light) in enumerate(strips()):
        chosen = [r for r in readings if r["x"] == x]
        centre, = [r for r in chosen if r["fraction"] == .5]
        ax = fig.add_axes([.082+i*.307, .294, .258, .408])
        style(ax)
        lo, mid, hi = chosen
        ax.set_title(f"Column {x:,} px", loc="left", pad=23, color=INK, fontsize=12, weight="bold")
        ax.text(0, 1.025, f'{lo["projected_cm"]:.2f}–{hi["projected_cm"]:.2f} cm on the card scale',
                color=COPPER, fontsize=9.6, transform=ax.transAxes)
        ax.set(xlim=(1360, 2260), ylim=(0, 210))
        ax.set_xticks([1400, 1600, 1800, 2000, 2200])
        ax.set_yticks([0, 50, 100, 150, 200])
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Smoothed brightness (0–255)", color=INK, labelpad=6)
        ax.axvspan(centre["upper_y"], centre["lower_y"], color="#f5ddbd", zorder=1)
        for edge in ("upper_y", "lower_y"):
            ax.axvline(mid[edge], color=COPPER, linewidth=1.2, zorder=2)
            ax.axvspan(lo[edge], hi[edge], color="#e08c58", alpha=.42, zorder=1)
        ax.plot(y, light, color=BLUE, lw=2.3)
    fig.text(.514, .211, "Image row from top to bottom (pixels)", color=INK, ha="center", size=10.2)
    fig.text(.048, .133, "The shaded band uses a 50% threshold at each edge. Darker margins show how the contacts move between 35% and 65%.",
             color=INK, fontsize=10)
    fig.text(.048, .09, "Perspective, snow within the deposit and unknown pit correspondence prevent a comparison of true bed thickness through time.",
             color=INK, fontsize=10)
    fig.text(.048, .043, "Source   Numerical profiles from AVO photograph 18280, Katharine F. Bull, AVO/ADGGS. No event is assigned to the band.",
             color=STEEL, fontsize=9.4)
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    out = parser.parse_args().output
    out.mkdir(exist_ok=True, parents=True)
    support(out / "coverage.png")
    photograph(out / "hut-profiles.png")


if __name__ == "__main__":
    main()
