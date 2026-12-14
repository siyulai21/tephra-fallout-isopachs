"""Draw the Tambora audit plates from public geography, the cruise record and stored summaries."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
import matplotlib.ticker as mt
import numpy as np
import shapely

from . import tambora_archive as a
from .wrapped_angular import tambora_effects as study

INK = "#142e43"
MUTED = "#495e6d"
RULE = "#cbd6db"
BLUE = "#16578c"
TEAL = "#06736b"
RUST = "#b14422"
GOLD = "#eca947"
OCEAN = "#e8f4f6"
LAND = "#dcdac9"
HALO = [pe.withStroke(linewidth=2.5, foreground="white", alpha=0.94)]


def layout(fig, x, y, s, size=12, bold=False, c=INK, **kw):
    return fig.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal", color=c, va="top", **kw)


def spines(ax, boxed=False):
    ax.tick_params(length=0, pad=7, labelsize=10, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(boxed)
        spine.set_color(RULE)
    ax.set_axisbelow(True)
    ax.grid(True, color=RULE, lw=0.62)


def background(ax):
    folder = a.ROOT / "src/empirical_isopach/assets"
    path = folder / "ne_10m_land.geojson.gz"
    if a.digest(path) != json.loads((folder / "land-source.json").read_bytes())["gzip_sha256"]:
        raise ValueError("Natural Earth asset mismatch")
    terrain = shapely.from_geojson(gzip.decompress(path.read_bytes()))
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    for j, feature in enumerate(terrain.geoms):
        clipped = shapely.clip_by_rect(feature, x0 - 0.2, y0 - 0.2, x1 + 0.2, y1 + 0.2)
        for g in shapely.get_parts(clipped):
            if g.geom_type != "Polygon":
                continue
            ax.fill(*g.exterior.xy, color=LAND if j == 0 else OCEAN, ec="#989a86", lw=0.55, zorder=1)
            for ring in g.interiors:
                ax.fill(*ring.xy, color=OCEAN, ec="#989a86", lw=0.42, zorder=1)


def wire(r):
    return tuple(float(r["wire_" + k] or r["start_" + k]) for k in ("lon", "lat"))


def mark(ax, x, y, shape, color, sz=8, edge="white", z=5):
    ax.plot(
        x,
        y,
        marker=shape,
        markersize=sz,
        markerfacecolor=color,
        markeredgecolor=edge,
        markeredgewidth=1.05,
        lw=0,
        zorder=z,
    )


def geography():
    regs = {r["station"]: r for r in a.rows(a.AUDIT / "snellius.csv")}
    old = {r["location"]: r for r in a.rows(a.AUDIT / "supplied-crosswalk.csv")}
    fig = plt.figure(figsize=(12, 11.1))
    layout(fig, 0.055, 0.971, "Where were the Tambora cores taken?", 22, True)
    layout(
        fig,
        0.055,
        0.924,
        "Flores Sea and adjoining waters   /   Snellius expedition, 1929–1930",
        12,
        False,
        MUTED,
    )
    ax = fig.add_axes([0.098, 0.32, 0.861, 0.533])
    ax.set(xlim=(113.5, 122.8), ylim=(-9.58, -4.26))
    ax.set_aspect(1 / np.cos(np.deg2rad(7)))
    ax.set_facecolor(OCEAN)
    ax.set_xticks(range(114, 123, 1))
    ax.set_yticks(range(-9, -4))
    ax.xaxis.set_major_formatter(mt.StrMethodFormatter("{x:.0f}°E"))
    ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda x, p: f"{-x:g}°S"))
    spines(ax, True)
    background(ax)
    for s, x, y in [
        ("Java", 113.92, -8.12),
        ("Bali", 115.08, -8.53),
        ("Lombok", 116.29, -8.68),
        ("Sumbawa", 117.79, -8.83),
        ("Flores", 121.76, -8.69),
        ("Sulawesi", 119.94, -5.08),
        ("Sumba", 119.56, -9.45),
        ("F L O R E S   S E A", 120.78, -6.67),
    ]:
        ax.text(x, y, s, color=MUTED, fontsize=10, style="italic", ha="center", va="center", zorder=2)
    for k, xadj, yadj in [("167", 0.17, 0.06), ("T84-27", 0.24, -0.19)]:
        r = old[k]
        orig, printed = [
            tuple(float(r[pref + "_" + axis]) for axis in ("lon", "lat")) for pref in ("supplied", "compiled")
        ]
        ax.annotate(
            "",
            xy=printed,
            xytext=orig,
            arrowprops=dict(arrowstyle="->", linewidth=1.3, color=RUST, ls=(0, (3, 2)), shrinkA=4, shrinkB=5),
        )
        ax.plot(*orig, marker="x", ms=9, mew=2, color=RUST, zorder=6)
        x, y = orig
        ax.text(
            x + xadj,
            y + yadj,
            f"{k}    {float(r['offset_km']):.1f} km",
            fontsize=10,
            fontweight="bold",
            color=RUST,
            path_effects=HALO,
            zorder=7,
        )
        if k == "T84-27":
            mark(ax, *printed, "D", RUST, 7)
            ax.text(
                printed[0] - 0.12,
                printed[1] - 0.03,
                "T84-27 in Table 1",
                fontsize=9.8,
                ha="right",
                color=RUST,
                path_effects=HALO,
            )
    offsets = {
        "167": (7, -13),
        "172": (-9, 7),
        "173": (-7, 9),
        "174": (-15, -16),
        "175": (7, 7),
        "179": (-22, 6),
        "180": (8, -6),
        "170": (-32, -6),
    }
    for key, r in regs.items():
        x, y = wire(r)
        s, c, size = (
            ("o", BLUE, 9)
            if key in a.WIRE
            else ("s", TEAL, 9)
            if key in {"174", "175", "179"}
            else ("o", "#798b99", 5.6)
        )
        mark(ax, x, y, s, c, size)
        if key in offsets:
            ax.annotate(
                key,
                (x, y),
                xytext=offsets[key],
                textcoords="offset points",
                fontsize=10.5,
                fontweight="bold",
                color=c,
                path_effects=HALO,
                zorder=6,
            )
    mark(ax, *a.VENT, "^", INK, 11)
    ax.text(118.13, -8.32, "Tambora", color=INK, weight="bold", path_effects=HALO, zorder=7)
    keys = [
        ("o", BLUE, "Included equivalent"),
        ("s", TEAL, "Additional 3 cm report"),
        ("o", "#798b99", "Other ash occurrence"),
        ("x", RUST, "Supplied discrepancy"),
    ]
    fig.legend(
        handles=[Line2D([], [], marker=m, lw=0, color=c, markersize=7, label=t) for m, c, t in keys],
        loc="center",
        bbox_to_anchor=(0.525, 0.881),
        ncol=4,
        frameon=False,
        fontsize=10,
        handletextpad=0.28,
        columnspacing=1.25,
    )
    layout(fig, 0.053, 0.287, "Ship track relative to the interpolated wire position", 14, True)
    layout(
        fig,
        0.053,
        0.258,
        "Offsets in km, east to the right and north up. Red diamonds show the 2014 compilation.",
        10.7,
        False,
        MUTED,
    )
    for j, key in enumerate(a.WIRE):
        r = regs[key]
        ax = fig.add_axes([0.065 + 0.23 * j, 0.063, 0.183, 0.157])
        x, y = wire(r)
        xx, yy = [], []
        for p in ("start", "end", "compiled"):
            az, _, m = a.GEOD.inv(x, y, float(r[p + "_lon"]), float(r[p + "_lat"]))
            xx.append(m * np.sin(np.deg2rad(az)) / 1000)
            yy.append(m * np.cos(np.deg2rad(az)) / 1000)
        ax.set(xlim=(-14, 14), ylim=(-14, 10), xticks=[-10, 0, 10], yticks=[-10, 0, 10])
        ax.set_aspect("equal")
        spines(ax, True)
        ax.tick_params(labelsize=8)
        if j:
            ax.tick_params(labelleft=False)
        ax.plot([0, xx[2]], [0, yy[2]], color=RUST, lw=1.15, ls=(0, (3, 2)))
        mark(ax, xx[2], yy[2], "D", RUST, 6.5)
        ax.plot(xx[:2], yy[:2], "-o", lw=2, color=BLUE, ms=5, mfc="white", mew=1.4)
        mark(ax, 0, 0, "o", BLUE, 6)
        ax.text(0.055, 0.91, key, color=INK, weight="bold", va="top", fontsize=11, transform=ax.transAxes)
        ax.text(
            0.05,
            0.055,
            f"{float(r['compiled_to_wire_km']):.1f} km",
            va="bottom",
            fontsize=9,
            transform=ax.transAxes,
            color=RUST,
        )
    layout(
        fig,
        0.053,
        0.024,
        "van Riel (1938)  •  Neeb (1943)  •  Kandlbauer & Sparks (2014)  •  Natural Earth 1:10 million",
        9,
        False,
        MUTED,
    )
    return fig


def sensitivity():
    values = study.fits(study.OUT)
    for name, expected in study.results(values).items():
        if expected != (study.OUT / name).read_bytes():
            raise ValueError("Review changed " + name)
    effects = study.read(study.OUT / "effects.csv")
    fig = plt.figure(figsize=(12, 8.5))
    layout(fig, 0.05, 0.95, "How much do the source choices matter?", 22, True)
    layout(
        fig,
        0.05,
        0.89,
        "Tambora 1815   /   Changes in the integral of the pointwise median thickness",
        12,
        False,
        MUTED,
    )
    layout(fig, 0.05, 0.805, "A     Changes over 24 possible orders", 14, True)
    layout(
        fig,
        0.05,
        0.76,
        "Dots show geometric means. Lines span the smallest and largest increments across orders.",
        10.5,
        False,
        MUTED,
    )
    ax = fig.add_axes([0.335, 0.49, 0.54, 0.23])
    spines(ax)
    ax.grid(False, axis="y")
    ax.set(xlim=(-18, 15), ylim=(-0.53, 3.55), xticks=[-15, -10, -5, 0, 5, 10], yticks=[])
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda x, _: f"{x:g}%"))
    ax.axvline(0, lw=1.1, color=MUTED)
    for i, (r, label) in enumerate(
        zip(
            effects,
            [
                "Use both table positions",
                "Remove the Ternate point",
                "Remove three dust proxies",
                "Remove foot and Batavia",
            ],
            strict=True,
        )
    ):
        y = 3 - i
        lo, md, hi = (float(r[k]) for k in ("min_pct", "geometric_change_pct", "max_pct"))
        color = BLUE if md < 0 else RUST
        ax.plot([lo, hi], [y, y], color=color, lw=2.7, marker="|", markersize=9, mew=1.5)
        mark(ax, md, y, "o", color, 10)
        ax.text(-0.525, y, label, transform=ax.get_yaxis_transform(), fontsize=11.5, va="center", color=INK)
        ax.text(
            1.095,
            y,
            f"{md:+.2f}%",
            transform=ax.get_yaxis_transform(),
            fontsize=12,
            va="center",
            ha="right",
            color=color,
            fontweight="bold",
        )
    layout(fig, 0.05, 0.393, "B     Effect of including cores, by distance from the vent", 14, True)
    layout(
        fig,
        0.05,
        0.35,
        "All three contrasts share a 530.1 km outer sampling radius. Values are changes in km³.",
        10.5,
        False,
        MUTED,
    )
    ax = fig.add_axes([0.335, 0.122, 0.54, 0.166])
    spines(ax)
    ax.grid(False, axis="y")
    ax.set(xlim=(-5, 15), ylim=(-0.5, 2.53), xticks=[-5, 0, 5, 10, 15], yticks=[])
    ax.axvline(0, lw=1.1, color=MUTED)
    for i, (r, label) in enumerate(
        zip(
            study.partitions(values)[:3],
            ["Include four cores", "Add 180 to the other three", "Include three without 180"],
            strict=True,
        )
    ):
        y = 2 - i
        left = 0
        u, v = r["inside_change_km3"], r["outside_change_km3"]
        for width, bg, fg in ((u, TEAL, "white"), (v, GOLD, INK)):
            ax.barh(y, width, left=left, height=0.59, color=bg, zorder=2)
            ax.text(
                left + 0.5 * width,
                y,
                f"{width:+.2f}",
                ha="center",
                va="center",
                color=fg,
                fontsize=10,
                fontweight="bold",
            )
            left = max(0, width)
        ax.text(-0.525, y, label, transform=ax.get_yaxis_transform(), fontsize=11.5, va="center", color=INK)
        ax.text(
            1.095,
            y,
            f"{u + v:+.2f}",
            transform=ax.get_yaxis_transform(),
            fontsize=12,
            va="center",
            ha="right",
            color=INK,
            fontweight="bold",
        )
    ax.text(1.095, 2.65, "NET", transform=ax.get_yaxis_transform(), color=MUTED, ha="right", fontsize=9)
    fig.legend(
        handles=[
            Line2D([], [], lw=9, solid_capstyle="butt", color=c, label=t)
            for c, t in [(TEAL, "Inside the common radius"), (GOLD, "Beyond all measurements")]
        ],
        loc="center",
        bbox_to_anchor=(0.56, 0.042),
        ncol=2,
        frameon=False,
        fontsize=10.5,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=a.AUDIT)
    folder = parser.parse_args().output
    a.verify_inputs()
    if any(a.encode(rows) != (a.AUDIT / name).read_bytes() for name, rows in a.build().items()):
        raise ValueError("Stale audit tables")
    folder.mkdir(parents=True, exist_ok=True)
    for draw, filename in [(geography, "stations.png"), (sensitivity, "changes.png")]:
        fig = draw()
        fig.savefig(folder / filename, dpi=170, facecolor="white", metadata={"Software": "Matplotlib"})
        plt.close(fig)
        print(filename, a.digest(folder / filename))


if __name__ == "__main__":
    main()
