"""Describe the predeclared relief check and reproduce private views of flagged profiles."""
from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
from PIL import Image, ImageDraw
import shapely as shp

from benchmarks import martinique_ign as ign
from benchmarks import pelee_may_shore as shore
from benchmarks.pelee_may_sources import AUDIT, ROOT, raster

FIGURE = AUDIT / "shore-checks.png"
PANEL_SHA = "cb6cf22eaa20459be548a0041ac2d486ec881834d70b8de7a3c8e052635dbf83"
FLAGS = ("P0021", "P0176", "P0415", "P0663", "P0785", "P0980", "P1197")
TRACE_SHA = "e9b287fb7cb8c9fde4d97f81ab54ded111597b0ec83043200853d50bd855f57c"


def traces():
    body = gzip.decompress(shore.TRACE.read_bytes())
    if sha256(body).hexdigest() != TRACE_SHA:
        raise ValueError("Unrecognized shoreline profile register")
    return list(csv.DictReader(io.StringIO(body.decode())))


def inspection(rgb, folder):
    if folder.resolve().is_relative_to(ROOT):
        raise ValueError("Use a private output directory outside the checkout")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows = traces()
    *_, us, vs = shore.design()
    for key in FLAGS:
        i = int(key[1:]) - 1
        u, v = us[i], vs[i]
        centre = len(u) // 2
        if rows[i]["trace"] != shore.classify(rgb[v, u]):
            raise ValueError("Unmatched pixel trace")
        x0, y0 = int(u[centre]) - 110, int(v[centre]) - 105
        original = Image.fromarray(rgb[y0:y0 + 210, x0:x0 + 220])
        result = Image.new("RGB", (444, 210), "white")
        result.paste(original)
        marked = original.copy()
        pen = ImageDraw.Draw(marked)
        for j, (x, y) in enumerate(zip(u, v, strict=True)):
            colour = "#0066ce" if j < centre else "#8d0084"
            pen.point((int(x) - x0, int(y) - y0), colour)
        pen.ellipse((107, 102, 113, 108), outline="#f79700", width=1)
        for delta in shore.transitions(rows[i]["trace"]):
            x = int(round(np.interp(delta, shore.OFFSETS, u))) - x0
            y = int(round(np.interp(delta, shore.OFFSETS, v))) - y0
            pen.ellipse((x - 6, y - 6, x + 6, y + 6), outline="#ff1818")
        result.paste(marked, (224, 0))
        result.save(folder / f"{key}.png")


def _figure():
    rows = traces()
    stats = json.loads(shore.REPORT.read_text(encoding="utf-8"))
    valid = [r for r in rows if r["status"] == "single"]
    both = [r for r in valid if r["low"] == "single"]
    if (len(valid), len(both)) != (824, 808):
        raise ValueError("Changed profile diagnoses")
    navy, muted, grid, cool, warm = "#17384b", "#526a75", "#d3dfe4", "#13777a", "#a64d17"
    fig = Figure(figsize=(12.5, 7.85), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.055, 0.944, "Where the printed relief meets the sea", fontsize=23,
             color=navy, weight="bold")
    fig.text(0.055, 0.895, "Montagne Pelée   /   Supplementary Fig. 3 against the modern Martinique shoreline",
             fontsize=13, color=muted)
    ax = fig.add_axes([0.065, 0.17, 0.42, 0.635])
    ax.set_title("A     Crossing locations", loc="left", color=navy, weight="bold", pad=12)
    ax.set_aspect("equal")
    for poly in ign.land().geoms:
        e, n = shp.get_coordinates(poly).T / 1000
        ax.fill(e, n, fc="#e9efea", ec=muted, lw=0.35, zorder=1)
    for r in rows:
        if r["status"] != "single":
            continue
        e, n = float(r["e_5490"]) / 1000, float(r["n_5490"]) / 1000
        d = float(r["map_minus_high_m"])
        color = cool if d < 0 else warm if d > 0 else navy
        ax.plot(e, n, marker="o", markersize=1.8 if abs(d) <= 100 else 4.2,
                markeredgewidth=0, color=color, zorder=3)
    for code, dx, dy in [("P0021", 2, -0.8), ("P0415", -9.5, 1.5),
                          ("P0785", -9.2, 3.0), ("P1197", -7.8, 3.5)]:
        r = rows[int(code[1:]) - 1]
        p, q = float(r["e_5490"]) / 1000, float(r["n_5490"]) / 1000
        ax.annotate(code, (p, q), (p + dx, q + dy), color=navy, fontsize=8.3,
                    arrowprops=dict(arrowstyle="-", lw=0.6, color=navy, shrinkB=3),
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=.92), zorder=4)
    ax.set_xlim(687, 739)
    ax.set_ylim(1590, 1649)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel("Easting (km)   ·   RGAF09 / UTM 20N")
    ax.set_ylabel("Northing (km)")
    ax.text(0.02, 0.035, "Larger dots exceed 100 m", transform=ax.transAxes, fontsize=8.7,
            color=muted, bbox=dict(facecolor="white", edgecolor="none", alpha=.95))
    chart = fig.add_axes([0.54, 0.56, 0.425, 0.245])
    chart.set_title("B     High-water offsets", loc="left", color=navy, weight="bold", pad=12)
    signed = np.array([int(r["map_minus_high_m"]) for r in valid])
    unique, amounts = np.unique(signed, return_counts=True)
    chart.bar(unique, amounts, width=7, color=np.where(unique < 0, cool, np.where(unique > 0, warm, navy)))
    chart.axvline(0, lw=0.7, color=navy)
    chart.set_xlim(-550, 550)
    chart.set_xlabel("Relief edge minus modern shore (m)")
    chart.set_ylabel("Profiles")
    chart.legend(handles=[Line2D([], [], color=c, lw=4, label=l)
                          for c, l in ((cool, "Seaward"), (warm, "Inland"))],
                 loc="upper right", frameon=False, fontsize=9)
    chart.text(.03, .84, "824 unique crossings\nMedian −40 m", color=navy, fontsize=10,
               transform=chart.transAxes, va="top")
    for pane in (chart, ax):
        pane.spines[["top", "right"]].set_visible(False)
        pane.spines[["left", "bottom"]].set_color(muted)
        pane.grid(which="major", color=grid, linewidth=0.55, zorder=0)
        pane.set_axisbelow(True)
        pane.tick_params(labelsize=9, colors=muted)
    fig.text(.54, .421, "C     Absolute offsets by region", fontsize=12, weight="bold", color=navy)
    xs = (.54, .76, .804, .872, .942)
    summary = [("Region", "Used", "All", "Median", "95th")]
    for name, s in [*stats["quadrants"].items(), ("NW near vent", stats["volcano_northwest"])]:
        h = s["high"]
        summary.append((name, str(h["n"]), str(s["total"]), f"{h['abs_median_m']:g} m",
                        f"{h['abs_p95_m']:g} m"))
    for i, cells in enumerate(summary):
        for j, (x, v) in enumerate(zip(xs, cells, strict=True)):
            fig.text(x, .379 - .038 * i, v, ha="left" if not j else "right",
                     fontsize=10, weight="bold" if i == 0 else "normal", color=navy)
    fig.text(.54, .143, "NW near vent is a subset. Signed offsets follow the local shore normal.",
             color=muted, fontsize=8.7)
    fig.text(.055, .080, "Of 2,017 profiles, 1,013 failed the high-water geometry check, 177 had no qualifying edge "
             "and 3 had multiple edges.", fontsize=10.5, color=navy)
    fig.text(.055, .037, "Michaud-Dubuy et al. (2025), Fig. S3    ·    © IGN, BD TOPO® D972, 15 June 2026, "
             "Licence Ouverte 2.0    ·    Diagnostic only", fontsize=9.3, color=muted)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", metadata={"Software": "tephra-fallout-isopachs"})
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--cards", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if bool(args.pdf) != bool(args.cards):
        parser.error("For private review, supply both --pdf and --cards")
    if args.cards:
        inspection(raster(args.pdf), args.cards)
    if args.verify:
        traces()
        if sha256(FIGURE.read_bytes()).hexdigest() != PANEL_SHA:
            raise ValueError("Changed shoreline plate")
        with Image.open(FIGURE) as im:
            if im.size != (1875, 1177):
                raise ValueError("Unexpected plate size")
            im.verify()
    else:
        with mpl.rc_context({"font.family": "DejaVu Sans", "axes.titlesize": 12,
                             "axes.labelsize": 10, "axes.labelcolor": "#17384b"}):
            FIGURE.write_bytes(_figure())


if __name__ == "__main__":
    main()
