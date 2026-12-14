"""Graphical checks of USGS OFR 01-370, 1992 Crater Peak June transect and area fit."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.spurr_1992_figure9 import FOLDER, ROOT, build, integrate, tail


INK, BLUE, RED, GRAY, OCHRE = "#162837", "#095a78", "#ad3825", "#52646d", "#966219"


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def draw(path):
    for name, data in build().items():
        if (FOLDER / name).read_bytes() != data:
            raise ValueError(f"Check the figure calculation before plotting {name}")
    audit = ROOT / "data/audits/spurr-1992"
    stations = {r["id"]: float(r["vent_range_km"]) for r in read(audit / "station-positions.csv")}
    cases = read(audit / "june/localities.csv")
    points = [r for r in read(FOLDER / "points.csv") if r["calibration"] == "ticks"]
    results = [r for r in read(FOLDER / "volumes.csv") if r["lines"] == "printed"]
    fig = plt.figure(figsize=(15.3, 6.8), facecolor="white")
    fig.text(.045, .923, "June 1992   /   The graph and the published volume disagree",
             fontsize=19.5, color=INK, weight="bold")
    fig.text(.045, .865, "Crater Peak, Alaska     •     USGS Open-File Report 01-370, Figure 9, Table 1 and Table 7",
             fontsize=11.5, color=GRAY)
    a, b, c = (fig.add_axes([left, .306, .243, .441]) for left in (.075, .400, .725))
    for ax, label in zip((a, b, c), ("A    Distance along track", "B    Reading the fitted lines",
                                     "C    Volume integrated over area")):
        ax.set_title(label, fontsize=12, pad=14, weight="bold", color=INK, loc="left")
        ax.grid(axis="y", alpha=.35, lw=.65, color="#aab5ba")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b3c2c8")
        ax.tick_params(length=0, pad=6, colors=GRAY, labelsize=9.5)
        ax.set_axisbelow(True)
        ax.xaxis.label.set_color(INK)
        ax.yaxis.label.set_color(INK)
    for ax in (a, b):
        ax.set_yscale("log")
        ax.set_yticks([.1, 1, 10, 100], labels=("0.1", "1", "10", "100"))
        ax.minorticks_off()
        ax.set_ylim(.1, 240)
        ax.set_ylabel("Thickness (cm)", labelpad=3)
    a.set_xscale("log")
    a.minorticks_off()
    a.set_xticks([1, 3, 10, 30, 100], labels=("1", "3", "10", "30", "100"))
    a.set_xlim(.5, 220)
    a.set_xlabel("Distance (km)", labelpad=6)
    a.set_ylim(.18, 240)
    for r in cases:
        if r["id"] not in stations:
            continue
        x = stations[r["id"]]
        depths = [float(v)/10 for v in r["source_mm"].split("-")]
        shade = BLUE if r["kind"] != "upper_limit" else OCHRE
        if len(depths) > 1:
            a.vlines(x, min(depths), max(depths), color=shade, lw=2)
            a.scatter([x, x], depths, color=shade, marker="_", s=65, lw=1.7)
        else:
            a.scatter([x], depths, color=shade, marker="o", s=32)
    for r in points:
        ax = a if r["panel"] == "A" else b
        ax.scatter(float(r["x_km"]), float(r["thickness_cm"]), s=32, marker="s",
                   ec=INK, fc="white" if r["mark"] == "open" else INK, zorder=6)
    for yy, label, shade, symbol in ((.89, "Figure 9A", INK, "s"), (.80, "July 1992", BLUE, "o"),
                                      (.71, "Sep. 1993", OCHRE, None)):
        if symbol:
            a.scatter([.56], [yy], color=shade, marker=symbol, s=32, transform=a.transAxes)
        else:
            a.plot([.56, .56], [yy-.018, yy+.018], color=shade, lw=1.6,
                   marker="_", ms=7, mew=1.4, transform=a.transAxes)
        a.text(.60, yy, label, color=shade, fontsize=10, transform=a.transAxes, va="center")
    for ax in (b, c):
        ax.set_xlabel("Square root of isopach area (km)", labelpad=6)
    b.set_xlim(-1, 41)
    c.set_xlim(0, 100)
    c.set_ylim(0, .048)
    c.set_ylabel("Cumulative bulk volume (km³)", labelpad=4)
    c.set_yticks([0, .01, .02, .03, .04], labels=["0", "0.01", "0.02", "0.03", "0.04"])
    c.axhline(.044, color=RED, lw=1.8, ls=(0, (5, 2)))
    c.text(97, .041, "Table 7      0.044", color=RED, fontsize=10.5, weight="bold",
           va="top", ha="right")
    c.axvline(40, ls=":", color=GRAY, lw=1.15)
    c.text(42, .005, "End of plot", color=GRAY, fontsize=9.5)
    c.text(42, .002, "in Figure 9B", color=GRAY, fontsize=9.5)
    for r in results:
        p, q = [(float(r[f"{s}_intercept_cm"]), float(r[f"{s}_k_per_km"]))
                for s in ("proximal", "distal")]
        hinge, prox, distal = integrate(p, q)
        ticks = r["calibration"] == "ticks"
        shade = BLUE if ticks else OCHRE
        style = "-" if ticks else "--"
        for x, pair in ((np.linspace(0, hinge, 80), p), (np.linspace(hinge, 40, 90), q)):
            b.plot(x, pair[0]*np.exp(-pair[1]*x), ls=style, color=shade, lw=1.9)
        x = np.linspace(0, 100, 501)
        volume = [tail(p, 0)-tail(p, z) if z <= hinge else prox+distal-tail(q, z) for z in x]
        c.plot(x, volume, ls=style, color=shade, lw=2.05)
        label = "Ticks" if ticks else "Frame"
        c.text(97, .022 if ticks else .0312, f"{label}     {prox+distal:.4f}",
               ha="right", color=shade, fontsize=10, weight="bold")
        yy = .74 if ticks else .64
        b.plot([.48, .57], [yy, yy], transform=b.transAxes, color=shade, ls=style, lw=2)
        b.text(.60, yy, "Positive ticks" if ticks else "Frame ends", color=shade,
               fontsize=10, transform=b.transAxes, va="center")
    b.text(.48, .84, "■  Figure 9B points", transform=b.transAxes, color=INK, fontsize=10)
    fig.text(.045, .134, "A    July and September mark the survey dates for the June bed. The 1993 ranges show the raw snow observations. Both axes use log spacing here.",
             color=GRAY, fontsize=10.2)
    fig.text(.045, .091, "B    Two calibrations of the same graph. The positive ticks avoid the printed zero on a logarithmic scale. The frame reading assumes 0.1 cm there.",
             color=GRAY, fontsize=10.2)
    fig.text(.045, .048, "C    The labels give extrapolated totals to infinite area under the method of Fierstein and Nathenson (1992). The report omits the original area table.",
             color=GRAY, fontsize=10.2)
    fig.savefig(path, dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FOLDER / "reconstruction.png")
    draw(parser.parse_args().output)
