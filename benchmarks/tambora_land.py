"""Replay the Tambora land-site audit. No download, station moves or fitting."""

import argparse
from pathlib import Path

import numpy as np
import shapely as sh
from shapely.affinity import scale

from src.empirical_isopach.visualization.shorelines import geometry

from .tambora_archive import AUDIT, GEOD, VENT, digest, encode, km
from .tambora_marine import check_sites
from .tambora_origins import LAND, land_limit, results

HERE = AUDIT / "land"
GRIDS = HERE / "grids.npz"
GRID_SHA = "68376833eaccb0637da337d65ecfa105772cd98a467613de97123d81884e449b"
GLO = "Copernicus_DSM_COG_10_S09_00_E117_00_DEM.tif"
GLO_SHA = "59e1fcdb1dea9dd39e02c162b14642cc9cec0f1e9a6924109001ec39427c5c2c"
ASSETS = {
    "ESA_WorldCover_10m_2020_v100_S09E117_Map.tif":
        "569ce792ada96034f5e1ceef5129fc865235cf2c47cc147b20cb105949ad280e",
    "ESA_WorldCover_10m_2021_v200_S09E117_Map.tif":
        "36fea99abd0e16926460952234ef910be66999ce709b3839b4a02785a3c576f5",
}


def extract(folder):
    from .andes_calbuco_water import block

    classes = []
    for filename, expected in ASSETS.items():
        path = folder / filename
        if digest(path) != expected:
            raise ValueError(f"WorldCover source changed: {filename}")
        for lon, lat, _ in LAND.values():
            c = round((lon - 117) * 12000)
            r = round((-6 - lat) * 12000)
            classes.append(block(path, (c - 180, r - 180, 360, 360), "water"))
    if digest(folder / GLO) != GLO_SHA:
        raise ValueError("Copernicus surface model changed")
    heights = []
    for lon, lat, _ in LAND.values():
        c = round((lon - 117) * 3600)
        r = round((-8 - lat) * 3600)
        heights.append(block(folder / GLO, (c - 36, r - 36, 73, 73), "elevation"))
    return np.stack(classes).reshape(2, 5, 360, 360), np.stack(heights)


def read_grids(path=GRIDS, folder=None):
    if digest(path) != GRID_SHA:
        raise ValueError("Reconcile the archived raster windows")
    with np.load(path, allow_pickle=False) as data:
        cells, heights = data["classes"], data["metres"]
    if (cells.dtype != np.uint8 or cells.shape != (2, 5, 360, 360)
            or heights.shape != (5, 73, 73) or not np.isfinite(heights).all()):
        raise ValueError("Unexpected window format")
    if folder:
        raw, z = extract(folder)
        if not np.array_equal(raw, cells) or not np.array_equal(z, heights):
            raise ValueError("Archived windows differ from the native rasters")
    return cells, heights


def shoreline(tier):
    region = sh.box(116.8, -8.8, 118.2, -7.8)
    land = sh.Polygon()
    for level in (1, 5, 2, 3, 4):
        parts = sh.get_parts(geometry(f"{tier}/29/8/{level}"))
        layer = sh.union_all(parts[sh.intersects(region, parts)])
        land = land.union(layer) if level % 2 else land.difference(layer)
    if not land.is_valid or land.is_empty:
        raise ValueError("Check GSHHG polygons")
    return land


def coast(land, lon, lat):
    pt = sh.Point(lon, lat)
    # Local east and north km per degree. Only the distance column uses this projection.
    east = km((lon, lat), (lon + 0.001, lat)) * 1000
    north = km((lon, lat - 0.0005), (lon, lat + 0.0005)) * 1000
    dist = scale(land.boundary, east, north, origin=pt).distance(pt)
    yield f"{dist if land.covers(pt) else -dist:.3f}"
    for x, y in ((lon - 0.005, lat - 0.005), (lon, lat - 0.01)):
        box = sh.box(x, y, x + 0.01, y + 0.01)
        yield f"{100 * box.intersection(land).area / box.area:.3f}"


def terrestrial(cells):
    return np.isin(cells, (10, 20, 30, 40, 50, 60))


def observations(cells, heights):
    maps = {tier: shoreline(tier) for tier in "fh"}
    for i, (key, (lon, lat, d)) in enumerate(LAND.items()):
        row = dict(site=key, vent_minus_table_km=f"{km(VENT, (lon, lat)) - d:.3f}")
        for tier, land in maps.items():
            cols = ("inland_km", "round_pct", "trunc_pct")
            row.update({tier + "_" + k: v for k, v in zip(cols, coast(land, lon, lat))})
        for year, crop in zip((2020, 2021), cells[:, i]):
            row[f"centre_water_{year}"] = np.count_nonzero(crop[179:181, 179:181] == 80)
        for mode, start in (("round", 120), ("trunc", 180)):
            pair = cells[:, i, start:start + 120, start:start + 120]
            for year, crop in zip((2020, 2021), pair):
                row[f"{mode}_nonwater_{year}"] = np.count_nonzero(crop != 80)
            row[f"{mode}_both_terrestrial"] = np.count_nonzero(terrestrial(pair).all(axis=0))
        row["centre_m"] = f"{heights[i, 36, 36]:.2f}"
        for mode, start in (("round", 18), ("trunc", 36)):
            values = heights[i, start:start + 37, start:start + 37]
            row[f"{mode}_above_zero"] = np.count_nonzero(values > 0)
            row[f"{mode}_above_2m"] = np.count_nonzero(values > 2)
            row[f"{mode}_max_m"] = f"{values.max():.2f}"
        yield row


def joint_test(cells, example):
    """Exploratory overlap. Check actual cell centres, never select a station."""
    for i, (key, (x, y, d)) in enumerate(LAND.items()):
        row = dict(site=key)
        for label, half in (("round", 60), ("wider", 120)):
            box = slice(180 - half, 180 + half)
            r, c = np.nonzero(terrestrial(cells[:, i, box, box]).all(axis=0))
            xs = x + (c + 0.5 - half) / 12000
            ys = y - (r + 0.5 - half) / 12000
            row[f"{label}_cells"] = len(r)
            for name, (lon, lat) in (("working", VENT), ("example", example)):
                metres = GEOD.inv(np.full_like(xs, lon), np.full_like(ys, lat), xs, ys)[2]
                row[f"{label}_{name}"] = np.count_nonzero(np.abs(metres - d * 1000) <= 500)
        yield row


def draw(cells, path):
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle

    ink, mark = "#17384a", "#701742"
    colors = ("#c2e2ef", "#267561", "#eaa754")
    labels = ("Permanent water both years", "Terrestrial both years", "Other or mixed")
    fig, axes = plt.subplots(1, 5, figsize=(13.2, 4.95))
    fig.subplots_adjust(left=.027, right=.973, top=.74, bottom=.235, wspace=.08)
    fig.text(.027, .91, "How much land surrounds Tambora’s five reported field sites?",
             fontsize=20, weight="bold", color=ink)
    fig.text(.027, .845, "The cross marks the printed position. The square spans ±0.005° on both axes."
             "   •   North up, each view about 3.3 km wide.", color=ink, fontsize=12)
    for ax, key, pair in zip(axes, LAND, cells.transpose(1, 0, 2, 3)):
        land = terrestrial(pair).all(axis=0)
        water = (pair == 80).all(axis=0)
        grid = np.where(water, 0, np.where(land, 1, 2))
        ax.imshow(grid, cmap=ListedColormap(colors), interpolation="nearest", vmin=0, vmax=2,
                  extent=(0, 360, 0, 360))
        ax.set_title(key, color=ink, fontsize=13, weight="bold", pad=7)
        for color, line in (("white", 3.2), (mark, 1.6)):
            ax.add_patch(Rectangle((120, 120), 120, 120, fill=False, ec=color, lw=line))
            ax.plot(180, 180, marker="+", color=color, ms=12, mew=line)
        ax.set_xticks([])
        ax.set_yticks([])
        for edge in ax.spines.values():
            edge.set_visible(False)
        pct = land[120:240, 120:240].mean() * 100
        ax.set_xlabel(f"{pct:.1f}% terrestrial", fontsize=12, color=ink, labelpad=8)
    handles = [Patch(facecolor=c, label=l) for c, l in zip(colors, labels)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .097),
               frameon=False, ncol=3, fontsize=11, labelcolor=ink)
    fig.text(.5, .063, "Percentages count cells inside each square. Terrestrial excludes wetlands and mangroves.",
             ha="center", color=ink, fontsize=10)
    fig.text(.5, .018, "Zanaga et al.  •  © ESA WorldCover project 2020 & 2021, CC BY 4.0  •  "
             "Contains modified Copernicus Sentinel data (2020, 2021) processed by ESA WorldCover consortium",
             ha="center", color=ink, fontsize=8)
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geotiffs", type=Path, help="Also verify the original WorldCover and GLO-30 tiles")
    parser.add_argument("--output", type=Path, help="Regenerate tables and illustration in a new folder")
    args = parser.parse_args()
    check_sites()
    if land_limit() != (2.635, 2.647):
        raise ValueError("Reconcile the five-site minimum in DISTANCES.md")
    cells, heights = read_grids(folder=args.geotiffs)
    origins = list(results())
    example = next((r["example_east"], r["example_lat"]) for r in origins
                   if (r["mode"], r["group"], r["omit"]) == ("round", "land", "TB-080"))
    tables = {"coast.csv": encode(list(observations(cells, heights))), "origins.csv": encode(origins),
              "joint.csv": encode(list(joint_test(cells, example)))}
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, data in tables.items():
            (args.output / name).write_bytes(data)
        draw(cells, args.output / "coast.png")
    else:
        for name, data in tables.items():
            if (HERE / name).read_bytes() != data:
                raise ValueError(f"Reconcile {name}")
        print("Tambora land audit matches. Five land groups, four sea controls. No input changes.")


if __name__ == "__main__":
    main()
