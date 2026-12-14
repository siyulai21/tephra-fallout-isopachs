"""Plot the Crater Peak origin and the disputed Straight Creek Glacier station."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
import numpy as np
from PIL import Image

from benchmarks import spurr_1992_geodesy as g
from benchmarks.spurr_1992 import AUDIT

INK, BLUE, RED, GRAY = "#162837", "#095a78", "#a83828", "#52646d"
BOX = dict(boxstyle="round,pad=.3", fc="white", ec="none", alpha=.95)


def point(ax, xy, label, offset, color, marker="o", size=52):
    ax.scatter(*xy, marker=marker, s=size, color=color, edgecolors="white", linewidth=1.1, zorder=8)
    ax.annotate(label, xy=xy, xytext=offset, textcoords="offset points", zorder=7,
                color=color, fontweight="bold", fontsize=9, va="center",
                ha="left" if offset[0] > 0 else "right", bbox=BOX,
                arrowprops=dict(arrowstyle="-", color=color, lw=1.1, shrinkA=0, shrinkB=3))


def heading(fig, title, subtitle):
    fig.text(.05, .93, title, color=INK, weight="bold", size=19)
    fig.text(.05, .885, subtitle, color=GRAY, size=11)


def origin(folder, items):
    info = g.vent_audit()
    lon, lat = info["accepted_lonlat"]
    fig = plt.figure(figsize=(12.6, 7.6), facecolor="white")
    heading(fig, "Which point locates the 1992 vent?",
            "The vent lies 3.66 km from the Mount Spurr summit and about 535 m from each of the two Crater Peak reference points.")
    left = fig.add_axes([.05, .17, .418, .64])
    left.set_title("A    Field map and approximate vent", loc="left", fontsize=12, weight="bold", color=INK, pad=9)
    with Image.open(g.SOURCE / "usgs-b2139-p082.png") as image:
        frame = (654, 657, 1962, 1863)
        left.imshow(image.crop(frame), extent=(654, 1962, 1863, 657))
    x, y = [info["source_strokes_px"][name]["center"] for name in ("cross_X", "cross_Y")]
    left.add_patch(Circle((x, y), 61, fill=False, lw=2.2, color=RED))
    left.annotate("Vent cross", xy=(x-52, y-35), xytext=(757, 991), color=RED, weight="bold",
                  arrowprops=dict(arrowstyle="-", lw=1.5, color=RED), bbox=BOX)
    left.set_axis_off()
    right = fig.add_axes([.527, .17, .412, .64])
    right.set_title("B    Modern elevation contours every 50 m", loc="left", fontsize=12,
                    weight="bold", color=INK, pad=9)
    z = g.modern_terrain()
    lons = -153 + (np.arange(g.WEST, g.EAST)+.5)/3600
    lats = 62 - (np.arange(g.NORTH, g.SOUTH)+.5)/3600
    ix, iy = abs(lons-lon) < .024, abs(lats-lat) < .011
    xgrid, ygrid = np.meshgrid(lons[ix], lats[iy])
    az, _, dist = g.GEOD.inv(np.full_like(xgrid, lon), np.full_like(ygrid, lat), xgrid, ygrid)
    xs, ys = dist*np.sin(np.radians(az)), dist*np.cos(np.radians(az))
    colors = LinearSegmentedColormap.from_list("spurr", ["#b2d3d5", "#e4eeec", "#f8f5e8", "#d9b88b"])
    heights = z[iy][:, ix]
    levels = np.arange(1600, 2451, 50)
    right.contourf(xs, ys, heights, levels=levels, cmap=colors, extend="both")
    lines = right.contour(xs, ys, heights, levels=levels, linewidths=.52, colors="#556d74", alpha=.7)
    right.clabel(lines, [1800, 2000, 2200], fontsize=8)
    right.set_aspect("equal")
    right.set(xlim=(-830, 990), ylim=(-780, 920), xlabel="East of mapped vent (m)", ylabel="North of mapped vent (m)")
    right.set_xticks([-750, -500, -250, 0, 250, 500, 750])
    right.set_yticks([-750, -500, -250, 0, 250, 500, 750])
    right.tick_params(colors=GRAY, labelsize=9)
    for spine in right.spines.values():
        spine.set_color("#839299")
    def offset(loc):
        angle, _, rng = g.GEOD.inv(lon, lat, *loc)
        return rng*np.array([np.sin(np.radians(angle)), np.cos(np.radians(angle))])
    point(right, (0, 0), "Vent", (-47, 26), RED, "P", 125)
    point(right, offset(g.gazetteer()["1412855"][1]), "GNIS summit", (13, 25), BLUE, "^", 88)
    point(right, offset((-152-14/60, 61+16/60)), "GVP feature", (8, -31), BLUE)
    point(right, offset(items["CP92-J-01"].corrected), "June station 1", (-25, 15), INK)
    fig.text(.05, .077, "A    USGS Bulletin 2139, chapter 8, figure 1, p. 82. The plus marks the approximate vent inside the crater.", fontsize=10, color=INK)
    fig.text(.05, .044, "B    USGS 3DEP n62w153 (2017 data), GNIS 1412855, Smithsonian Crater Peak and OFR 01-370 station J1. Modern terrain is contextual.", fontsize=9.6, color=GRAY)
    fig.savefig(folder / "origin.png", dpi=165)
    plt.close(fig)
    with Image.open(g.SOURCE / "usgs-b2139-p082.png") as image:
        image.crop((877, 866, 1657, 1540)).save(folder / "vent-detail.png")


def flank(folder, items):
    fig = plt.figure(figsize=(12.6, 8.0), facecolor="white")
    heading(fig, "The evidence favors the east side for September station 3",
            "The field note and the table place it east of the glacier. Interpolation of its Figure 16 marker instead puts it on the opposite ridge.")
    map_ax = fig.add_axes([.05, .209, .9, .623])
    with Image.open(g.SOURCE / "tyonek-b6-1958.tif") as image:
        if image.size != (5413, 6558):
            raise ValueError("Check Tyonek B-6 georeferencing")
        map_ax.imshow(image.crop((1475, 4250, 3065, 4950)), extent=(1475, 3065, 4950, 4250))
    map_ax.set_axis_off()
    def coord(name, plate=False):
        s = items[f"CP92-{name}"]
        return g.historic_pixel(s.plot if plate else s.corrected)
    a, b = coord("S-03"), coord("S-03", True)
    map_ax.plot([a[0], b[0]], [a[1], b[1]], color="#523541", ls="--", lw=1.1)
    gap = g.distance(items["CP92-S-03"].corrected, items["CP92-S-03"].plot)
    map_ax.text((a[0]+b[0])/2, (a[1]+b[1])/2, f"{gap/1000:.2f} km",
                color=INK, ha="center", va="center", weight="bold", bbox=BOX)
    point(map_ax, b, "S3  plate", (-63, -9), RED, "D", 81)
    point(map_ax, a, "S3  table", (54, -16), BLUE, "o", 93)
    point(map_ax, coord("A-11"), "A11  table", (-45, 28), INK, "^", 58)
    point(map_ax, coord("S-05"), "S5  table", (51, 18), BLUE)
    point(map_ax, coord("S-05", True), "S5  plate", (-47, 21), RED, "D")
    point(map_ax, coord("A-07"), "A7  table", (34, -2), INK, "^", 57)
    point(map_ax, coord("S-04"), "S4  table", (35, 25), BLUE)
    map_ax.plot([1540, 1540+1000/5.36448], [4342, 4342], color=INK, lw=2.7)
    map_ax.text(1633, 4323, "1 km", va="bottom", ha="center", color=INK, weight="bold", bbox=BOX)
    map_ax.set_xlim(1475, 3065)
    map_ax.set_ylim(4950, 4250)
    fig.text(.05, .153, "September 3 and August 11 lie 54 m apart in the tables. A possible return visit supplies one reading per eruption.", color=INK, size=11, weight="bold")
    fig.text(.05, .108, "The reported 4,100 ft at S3 also fits the modern elevations near either candidate. Topography alone cannot identify the station.", color=GRAY, size=10)
    fig.text(.05, .067, "USGS Tyonek B-6 (1958, 1:63,360). Symbols use NAD27 positions from OFR 01-370 and independent readings of the plate symbols.", color=GRAY, size=9.5)
    fig.text(.05, .036, "A and S identify August and September. Blue circles and navy triangles use table locations. Red diamonds show alternative plate positions.", color=GRAY, size=9.5)
    fig.savefig(folder / "straight.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=AUDIT / "plates")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pos = g.positions()
    items = {s.id: s for s in g.stations(pos, g.plate_checks(pos))}
    origin(args.output, items)
    flank(args.output, items)


if __name__ == "__main__":
    main()
