"""Independent optical check on the St Vincent summit and origin hypotheses.

Recreate on a public cache with --cache PATH --fetch. The register fixes all
catalogue choices. Optionally verify the original search responses separately
via --catalog PATH. Cloud classification drives image inspection only.
"""
from __future__ import annotations

import argparse
import base64
import csv
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import zlib

import numpy as np
from PIL import Image

from benchmarks.st_vincent_crater import origins
from benchmarks.st_vincent_shoreline import header, keep
from benchmarks.st_vincent_sources import AUDIT, csv_rows
from benchmarks.st_vincent_windows import download, labels

OUT = AUDIT / "origin"
MOSAIC = OUT / "summit-tci.png"
PIN = {
    "queries": "77b69825684e1a44d4e5f9e8b323714955e7734ec9793e528286c4031fe4c6e0",
    "ranges": "be7f5931f580a9839dd6281254e8bf2e768a2a965dfda303898f571d38dde9d4",
    "scenes": "419bfe44f0ca3c2ca306835b8169026f328bc5e4eafa5e4721fa5adf92e456d5",
}
# Independent GDAL ReadAsArray on the same source blocks. Concatenate full
# SCL search areas in time order, TCI as two rows of three RGB images.
SCL = "4879f8ec7e5af617d2fad94e0950c761680721f94f90522ea8829acd49b480ab"
TCI = "a5d2d6ebf238cbb66377e4d215774184b410bb458a05419798e21d0b8b097f97"
LEFT, TOP = 695400, 1476200
# Approximate centre readings on native, unannotated 300 x 300 windows.
REFERENCES = {
    "jan_oval": (112, 160), "sep_relief": (126, 149), "sep_pale": (138, 145),
}


def register(key):
    path = OUT / f"catalog-{key}.csv"
    if sha256(path.read_bytes()).hexdigest() != PIN[key]:
        raise ValueError(f"Check scene catalogue {path}")
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def catalog(path):
    """Verify best tile cloud percentage per acquisition date from cached STAC."""
    by_day = {}
    for row in register("queries"):
        raw = (path / row["file"]).read_bytes()
        if sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("Historical catalogue response changed")
        features = json.loads(raw)["features"]
        if not len(features) == int(row["returned"]) == int(row["matched"]):
            raise ValueError("Catalogue not exhausted")
        for feature in features:
            if "_20PPV_" not in feature["id"]:
                continue
            date = feature["id"].split("_")[2]
            values = feature["properties"]
            old = by_day.get(date)
            if not old or values["eo:cloud_cover"] < old["properties"]["eo:cloud_cover"]:
                by_day[date] = feature
    scenes, ranges = [], register("ranges")
    for _, f in sorted(by_day.items()):
        p = f["properties"]
        scenes.append(dict(id=f["id"], datetime=p["datetime"], scene_cloud_pct=p["eo:cloud_cover"],
                           sun_elevation_deg=p["view:sun_elevation"], sun_azimuth_deg=p["view:sun_azimuth"],
                           processing_baseline=p["s2:processing_baseline"]))
        for r in ranges:
            if r["id"] == f["id"] and r["url"] != f["assets"][r["asset"]]["href"]:
                raise ValueError(f"Asset locator changed for {r['file']}")
    if csv_rows(scenes) != (OUT / "catalog-scenes.csv").read_bytes():
        raise ValueError("Selected acquisition list changed")


def decode(pair, cache, fetch):
    a, b = pair
    if any(a[k] != b[k] for k in ("id", "datetime", "asset", "url")):
        raise ValueError("Header and block identifiers differ")
    size, bands, step = (512, 1, 20) if a["asset"] == "scl" else (1024, 3, 10)
    t = header(download(a, cache, fetch))
    if ([t[i] for i in (256, 257, 258, 259, 262, 277, 317, 322, 323)] !=
            [109800 // step, 109800 // step, (8,) * bands, 8, 1 if bands == 1 else 2, bands, 2, size, size]
            or t[33550] != (step, step, 0) or t[33922] != (0, 0, 0, 600000, 1500000, 0)
            or t[34735][8:12] != (1025, 0, 1, 1) or t[34735][24:28] != (3072, 0, 1, 32620)):
        raise ValueError("Check Sentinel tie point, map units, tile size, CRS and bands")
    k = 2 * 11 + 9
    if (int(b["first_byte"]) != t[324][k] or int(b["last_byte"]) + 1 != t[324][k] + t[325][k]):
        raise ValueError("Selected tile differs from the TIFF index")
    raw = np.frombuffer(zlib.decompress(download(b, cache, fetch)), dtype=np.uint8)
    img = np.cumsum(raw.reshape(size, size, bands), axis=1, dtype=np.uint8)
    x0 = (LEFT - 600000) // step - 9 * size
    y0 = (1500000 - TOP) // step - 2 * size
    cut = img[y0:y0 + 3000 // step, x0:x0 + 3000 // step]
    return cut[55:105, 38:96, 0] if bands == 1 else cut


def quality(scene, cells):
    if cells.shape != (50, 58) or cells.max() > 11:
        raise ValueError("Check classification grid")
    counts = np.bincount(cells.ravel(), minlength=12)
    n = int(counts[8:12].sum())
    return dict(id=scene["id"], date=scene["datetime"][:10], cells=cells.size,
                classes_8_through_11=n, retain_tci="yes" if n * 4 < cells.size else "no",
                **{f"class_{i}": int(count) for i, count in enumerate(counts)})


def mosaic(cache, fetch=False):
    data, scenes = register("ranges"), register("scenes")
    pairs = {(a["id"], a["asset"]): (a, b) for a, b in zip(data[::2], data[1::2], strict=True)}
    if len(pairs) * 2 != len(data):
        raise ValueError("Duplicate range")
    rows, masks, windows = [], [], []
    for row in scenes:
        mask = decode(pairs.pop((row["id"], "scl")), cache, fetch)
        masks.append(mask)
        rows.append(quality(row, mask))
        if rows[-1]["retain_tci"] == "yes":
            windows.append(decode(pairs.pop((row["id"], "visual")), cache, fetch))
    if pairs or len(windows) != 6 or sha256(np.asarray(masks).tobytes()).hexdigest() != SCL:
        raise ValueError("Unexpected scene, missing band or SCL sample differs from GDAL")
    rgb = np.vstack([np.hstack(windows[:3]), np.hstack(windows[3:])])
    if sha256(rgb.tobytes()).hexdigest() != TCI:
        raise ValueError("TCI differs from GDAL")
    return csv_rows(rows), rgb


def comparisons():
    """Use pixel centres and the already tabulated metre-rounded origin hypotheses."""
    out = []
    for key, pt in origins().items():
        e, n = pt["east_m"], pt["north_m"]
        x, y = (e - LEFT) / 10 - .5, (TOP - n) / 10 - .5
        fields = {name + "_offset_m": round(10 * hypot(x-u, y-v)) for name, (u, v) in REFERENCES.items()}
        out.append(dict(name=key, east_m=e, north_m=n, pixel_x=round(x, 1), pixel_y=round(y, 1), **fields))
    return out


def figure():
    with Image.open(MOSAIC) as image:
        if image.size != (900, 600) or sha256(image.tobytes()).hexdigest() != TCI:
            raise ValueError("Review unannotated summit views")
    data = base64.b64encode(MOSAIC.read_bytes()).decode("ascii")
    positions = {r["name"]: (r["pixel_x"] + .5, r["pixel_y"] + .5) for r in comparisons()}
    scenes = register("ranges")[::2]
    dates = [f'{r["datetime"][:10]}    ·    {r["id"][:3]}' for r in scenes if r["asset"] == "visual"]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'width="1100" height="1432" viewBox="0 0 1100 1432" font-family="DejaVu Sans,sans-serif">',
        '<title>Summit of La Soufrière, St Vincent, before and after the explosive phase</title>',
        '<rect width="100%" height="100%" fill="#f3f6f7"/>',
        '<defs><clipPath id="tile"><rect width="300" height="300"/></clipPath>',
        f'<image id="raw" xlink:href="data:image/png;base64,{data}" width="900" height="600"/></defs>',
        labels(37, 48, "St Vincent   /   The summit before and after April 2021", 28, weight="bold"),
        labels(37, 82, "Sentinel-2 Level-2A true colour    ·    3 × 3 km each    ·    10 m grid    ·    WGS84 UTM 20N    ·    north up", 16),
    ]
    for j, label in enumerate(dates):
        x, y = 37 + j % 3 * 350, 135 + j // 3 * 385
        out += [labels(x, y - 11, label, 17, weight="bold"),
                f'<g transform="translate({x} {y}) scale(1.08)" clip-path="url(#tile)">',
                f'<use x="{-300 * (j % 3)}" y="{-300 * (j // 3)}" xlink:href="#raw"/></g>']
    out += [labels(37, 897, "Same windows with candidate positions", 23, weight="bold")]
    keys = [
        ("PEST", "P", "#ffd64f", 5.5, 9, -7),
        ("radar-3", "3", "#7cffdc", 4., -4, -10),
        ("radar-7", "7", "#7cffdc", 4., -3, 18),
        ("J9_effusive_vent", "J", "#ffacff", 4., -14, 16),
        ("F1_2021_crater", "F", "#ffacff", 4., -13, 15),
        ("S2_volcano", "S", "#ffacff", 4., 6, -5),
    ]
    for i, j in enumerate((0, 1, 4)):
        x, y = 37 + 350 * i, 952
        out += [labels(x, y - 12, dates[j], 17, weight="bold"),
                f'<g transform="translate({x} {y}) scale(1.08)" clip-path="url(#tile)">',
                f'<use x="{-300 * (j % 3)}" y="{-300 * (j // 3)}" xlink:href="#raw"/>']
        for key, label, color, radius, dx, dy in keys:
            u, v = positions[key]
            out += [f'<circle cx="{u:g}" cy="{v:g}" r="{radius}" fill="none" stroke="#172b41" stroke-width="3"/>',
                    f'<circle cx="{u:g}" cy="{v:g}" r="{radius}" fill="none" stroke="{color}" stroke-width="1.5"/>',
                    labels(u+dx, v+dy, label, 12, color, "bold",
                           'stroke="#172b41" stroke-width="3" paint-order="stroke"')]
        out += ['<path d="M 14 273 h 50" stroke="white" stroke-width="4"/>',
                labels(14, 264, "500 m", 13, "white", "bold",
                       'stroke="#172b41" stroke-width="3" paint-order="stroke"'), '</g>']
    out += [labels(37, 1312, "P  PEST source     ·     3 and 7  published radar centre markers     ·     J  dome vent     ·     F and S  locator symbols", 15, weight="bold"),
            labels(37, 1340, "Clouds, shadows and changing relief affect the view. The explosive-phase vent cannot be fixed by these later images.", 15),
            labels(37, 1388, "Contains modified Copernicus Sentinel data (2021, 2022). Added crops, labels, comparison marks and scale bars.", 14),
            "</svg>"]
    return ("\n".join(out) + "\n").encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="External range cache for 151 SCL and six TCI windows")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--catalog", type=Path, help="Optional original Earth Search response cache")
    p.add_argument("--raster", action="store_true", help="Render the annotated view using Inkscape")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.fetch and not args.cache:
        p.error("Choose --cache outside the repository")
    if args.catalog:
        catalog(args.catalog)
    if args.cache:
        rows, rgb = mosaic(args.cache, args.fetch)
        keep(OUT / "scene-check.csv", rows, args.write)
        if args.write:
            Image.fromarray(rgb).save(MOSAIC)
    keep(OUT / "position-check.csv", csv_rows(comparisons()), args.write)
    keep(OUT / "summit.svg", figure(), args.write)
    if args.raster:
        with TemporaryDirectory() as directory:
            png = Path(directory) / "summit.png"
            subprocess.run(["inkscape", str(OUT / "summit.svg"), "--export-filename", str(png)], check=True)
            with Image.open(png) as im:
                im.convert("RGB").save(OUT / "summit.jpg", quality=93, subsampling=0)
    print("Summit comparison checked")


if __name__ == "__main__":
    main()
