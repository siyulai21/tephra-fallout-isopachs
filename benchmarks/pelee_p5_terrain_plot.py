"""Rebuild an original Pelée P5 comparison, with the full DTM only in local memory."""
from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import shapely as shp

from benchmarks.pelee_may_cards import font
from benchmarks.pelee_may_sources import read
from benchmarks.pelee_p5_terrain import (
    HEIGHT_WIDTH, LEVELS, RANGE_WIDTH, run,
)
from benchmarks.pelee_p5_terrain_inputs import (
    AUDIT, FILL, FROM_IGN, centres, check_inputs, nearest_five, on_land, read_asc, rivers, tile,
)

IMAGE = AUDIT / "terrain-comparison.png"
DIGEST = "9c28da33b9766b1679cf273019a26d9ae7c2997c7d9807988020b480013275f1"
INK, MUTED, GRID = "#173046", "#475e70", "#c2d0d7"
GROUND, RADAR, RIVER = "#004e58", "#9f4b13", "#1062a4"
TARGET, JOINT, ANNULUS = "#d5f0d2", "#107149", "#80317d"
HIGH, HIGHEST, LOW, LOWEST = "#fbd7ac", "#e3a76c", "#bdd8ea", "#86afca"
WATER, DARK = "#ecf3f7", "#1d2632"
ORDER = ("194", "229", "232")
SIDE = 681
NODES = SIDE//3
SELECTED = {2056: "Bagasse", 2: "Rivière Capot", 1892: "Rivière Rouge", 425: "Rivière de Basse-Pointe"}


def local_mnt(files, x, y):
    z = np.full(x.shape, FILL)
    west, north = (x//5000)*5000, -((-y)//5000)*5000
    for e in np.unique(west):
        for n in np.unique(north[west == e]):
            idx = (west == e) & (north == n)
            d = read_asc(files[tile(e, n)], e, n)
            z[idx] = d[(n-y[idx])//5, (x[idx]-e)//5]
    return z


def details(q, files, lines, ground):
    """One 5 m DTM node per 3×3 block, clipped river lines, no smoothing."""
    e, n = nearest_five(q.xy)
    span = 5*np.arange(-(NODES//2), NODES//2+1)
    x, y = np.meshgrid(e+span, n-span)
    z = local_mnt(files, x, y)
    high, _ = on_land(x, y)
    land = high & (z != FILL)
    delta = z-q.altitude
    dr = np.hypot(x-q.origin[0], y-q.origin[1])-q.radius
    local = np.hypot(x-q.xy[0], y-q.xy[1])
    height = land & (abs(delta) <= HEIGHT_WIDTH)
    radial = land & (abs(dr) <= RANGE_WIDTH)
    for radius, row in ground.items():
        inside = local <= radius
        for key, mask in (("n", land), ("n_height", height), ("n_range", radial), ("n_joint", height & radial)):
            if np.count_nonzero(mask & inside) != int(row[key]):
                raise ValueError(f"Disagreement with {q.key} {radius} m {key}")
    colours = [WATER, LOWEST, LOW, TARGET, HIGH, HIGHEST, JOINT]
    palette = np.array([tuple(bytes.fromhex(v[1:])) for v in colours], np.uint8)
    idx = np.select([~land, height & radial, height, delta < -40, delta < 0, delta <= 40],
                    [0, 6, 3, 1, 2, 4], default=5)
    base = Image.fromarray(palette[idx]).resize((SIDE, SIDE), Image.Resampling.NEAREST)
    west = e-2.5*NODES
    north = n+2.5*NODES
    bounds = shp.box(west, north-5*NODES, west+5*NODES, north)
    strokes = []
    for name, line in lines:
        cut = shp.intersection(line, bounds)
        for path in shp.get_parts(cut):
            if path.geom_type == "LineString" and path.length > 0:
                strokes.append((name, list(path.coords)))
    return base, (west, north), strokes


def data(work):
    files = check_inputs(work)
    lines = []
    for info, line in rivers(files):
        if info["record"] in SELECTED:
            if info["name"] != SELECTED[info["record"]]:
                raise ValueError("River name mismatch")
            x, y = FROM_IGN.transform(*np.asarray(line.coords).T)
            lines.append((info["name"], shp.LineString(np.c_[x, y])))
    result = {}
    for q in centres():
        if q.site in ORDER and q.mode == "map" and q.plate == "F2":
            rows = {int(r["radius_m"]): r for r in read(LEVELS)
                    if r["method"] == "ground" and r["probe"] == q.key}
            result[q.site] = details(q, files, lines, rows)
    return result


@lru_cache(maxsize=None)
def face(size, bold):
    return font(size, bold)


def _text(pen, x, y, text, size=24, colour=INK, bold=False, anchor="lm", halo=False):
    pen.text((x, y), text, font=face(size, bold), anchor=anchor, fill=colour,
             stroke_width=3 if halo else 0, stroke_fill="white")


def cross(pen, x, y):
    for w, col in ((8, "white"), (4, ANNULUS)):
        pen.line((x-9, y-9, x+9, y+9), fill=col, width=w)
        pen.line((x-9, y+9, x+9, y-9), fill=col, width=w)


def spot(pen, x, y, r=8):
    pen.ellipse((x-r, y-r, x+r, y+r), fill=INK, outline="white", width=2)


def detail_map(inputs, q, ray):
    layer, (west, north), segments = inputs
    img = layer.copy()
    pen = ImageDraw.Draw(img)

    def pixel(x, y):
        return round((x-west)*.6-.5), round((north-y)*.6-.5)

    a, b = pixel(*q.xy)
    span = np.linspace(0, 2*np.pi, 4097)
    for radius in (q.radius-RANGE_WIDTH, q.radius+RANGE_WIDTH):
        line = [pixel(x, y) for x, y in zip(q.origin[0]+radius*np.cos(span),
                                           q.origin[1]+radius*np.sin(span), strict=True)]
        pen.line(line, fill=ANNULUS, width=3)
    for r in (105, 300):
        for t in range(0, 360, 4 if r == 105 else 2):
            pen.arc((a-r, b-r, a+r, b+r), t, t+(2 if r == 105 else 1), fill=INK, width=2)
    for name, line in segments:
        path = [pixel(*pt) for pt in line]
        pen.line(path, fill="white", width=6, joint="curve")
        pen.line(path, fill=RIVER, width=3, joint="curve")
    labels = {"194": [(123, 114, "Bagasse")],
              "229": [(85, 207, "Rivière Capot"), (392, 382, "Rivière Rouge")],
              "232": [(98, 159, "Rivière de Basse-Pointe")]}
    for x, y, label in labels[q.site]:
        _text(pen, x, y, label, 20, RIVER, True, halo=True)
    spot(pen, a, b)
    cross(pen, *pixel(*ray.xy))
    pen.rounded_rectangle((16, SIDE-70, 160, SIDE-15), radius=4, fill="white")
    _text(pen, 88, SIDE-50, "200 m", 19, INK, True, "mm")
    pen.line((28, SIDE-28, 148, SIDE-28), fill=INK, width=5)
    pen.rectangle((0, 0, SIDE-1, SIDE-1), outline="#9bb0b6", width=2)
    return img


def bars(pen, x0, top, rows, table):
    """A symmetric axis, with separate datum and elevation type for the two traces."""
    start, width = x0+183, 824
    scale = lambda h: round(start+width*(h+90)/180)
    for i in range(6):
        y = top+i*68
        if i % 2 == 0:
            pen.rectangle((x0-8, y-33, x0+1023, y+33), fill="#f3f6f8")
    pen.rectangle((scale(-10), top-33, scale(10), top+373), fill=TARGET)
    for z in (-80, -60, -40, -20, 0, 20, 40, 60, 80):
        pen.line((scale(z), top-33, scale(z), top+373), fill=INK if z == 0 else GRID,
                 width=2 if z == 0 else 1)
        _text(pen, scale(z), top-56, str(z).replace("-", "−"), 21, MUTED, anchor="mm")
    _text(pen, x0, top-56, "Site", 21, MUTED, True)
    _text(pen, x0+154, top-56, "Table", 21, MUTED, True, anchor="rm")
    for i, q in enumerate(rows):
        y = top+i*68
        _text(pen, x0, y, q.site+(" B" if q.unit == "B" else ""), 23, INK, True)
        _text(pen, x0+155, y, f"{q.altitude} m", 22, MUTED, anchor="rm")
        for key, offset, colour in (("ground", -12, GROUND), ("surface", 12, RADAR)):
            r = table[q.key, key]
            u, a, b, v, pt = [scale(float(r[f+"_m"])-q.altitude)
                              for f in ("min", "q10", "q90", "max", "nearest")]
            h = y+offset
            pen.line((u, h, v, h), fill=colour, width=2)
            pen.line((a, h, b, h), fill=colour, width=10)
            pen.ellipse((pt-8, h-8, pt+8, h+8), fill=colour, outline="white", width=2)


def draw(inputs):
    canvas = Image.new("RGB", (2211, 1750), "white")
    pen = ImageDraw.Draw(canvas)

    def text(x, y, *args, **kwargs):
        _text(pen, x, y, *args, **kwargs)

    queries = [q for q in centres() if q.plate == "F2"]
    lookup = {(q.site, q.mode): q for q in queries}
    maps = [q for q in queries if q.mode == "map"]
    table = {(r["probe"], r["method"]): r for r in read(LEVELS) if r["radius_m"] == "175"}
    text(49, 55, "Pelée P5   /   Do the mapped sections match their reported heights?", 47, INK, True)
    text(51, 114, "Three conflicting sites in Figure 2. Modern ground relative to Table S1, in metres. "
         "Grid north is up. Distances use one modern summit reference.", 26, MUTED)
    for i, site in enumerate(ORDER):
        x = 51+714*i
        q, ray = lookup[site, "map"], lookup[site, "ray"]
        title = f"{q.site}   ·   Unit {q.unit}"
        text(x, 181, title, 28, INK, True)
        text(x+SIDE-1, 181, f"{q.altitude} m     /     {q.radius/1000:.1f} km", 26, MUTED, False, "rm")
        canvas.paste(detail_map(inputs[site], q, ray), (x, 215))

    for x, col, caption in (
            (51, LOWEST, "Below −40"), (274, LOW, "−40 to −10"), (516, TARGET, "Within ±10"),
            (773, HIGH, "+10 to +40"), (1019, HIGHEST, "Above +40"), (1280, JOINT, "Both bands")):
        pen.rectangle((x, 932, x+38, 956), fill=col)
        text(x+54, 944, caption, 24, INK)
    pen.line((1560, 937, 1612, 937), fill=ANNULUS, width=3)
    pen.line((1560, 951, 1612, 951), fill=ANNULUS, width=3)
    text(1631, 944, "Range band ±50 m", 24, INK)
    spot(pen, 72, 997, 10)
    text(106, 997, "Map centre", 24)
    cross(pen, 331, 997)
    text(360, 997, "Same bearing at reported range", 24)
    for u in range(845, 900, 13):
        pen.line((u, 997, u+7, 997), fill=INK, width=3)
    text(922, 997, "175 and 500 m around map centre", 24)
    pen.line((1454, 997, 1512, 997), fill=RIVER, width=4)
    text(1530, 997, "Selected modern rivers", 24)

    pen.line((51, 1038, 2160, 1038), fill=GRID, width=2)
    text(51, 1091, "Height minus reported altitude within 175 m", 34, INK, True)
    for x, label, colour in ((1073, "Ground  /  IGN", GROUND), (1540, "Surface  /  Copernicus", RADAR)):
        pen.line((x, 1090, x+58, 1090), width=10, fill=colour)
        text(x+76, 1090, label, 25, colour, True)
    text(51, 1144, "Thin lines span the full range. Thick bars cover the 10th to 90th percentiles. "
         "Dots show the nearest eligible node. The green strip spans ±10 m.", 24, MUTED)
    bars(pen, 59, 1240, maps[:6], table)
    bars(pen, 1149, 1240, maps[6:], table)
    text(51, 1650, "Ground © IGN, RGE ALTI® Martinique 2015, MART87. Rivers © IGN, BD TOPO® June 2026. "
         "Open Licence 2.0. WorldDEM heights use EGM2008. Field datum unspecified.", 20, MUTED)
    text(51, 1687, "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and "
         "Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved",
         19, MUTED)
    text(51, 1722, "The organisations in charge of the Copernicus programme by law or by delegation do not incur "
         "any liability for any use of the Copernicus WorldDEM-30. See TERRAIN.md for terms.", 19, MUTED)
    stream = io.BytesIO()
    canvas.save(stream, format="PNG", compress_level=9)
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(verify=True)
    archived = IMAGE.read_bytes() if args.verify else None
    if args.upstream:
        image = draw(data(args.upstream))
        if args.verify and image != archived:
            raise ValueError("The rendered map differs from the archived figure")
        if not args.verify:
            IMAGE.write_bytes(image)
    elif not args.verify:
        parser.error("--upstream is needed for a fresh render")
    if args.verify and sha256(archived).hexdigest() != DIGEST:
        raise ValueError("Unexpected archived image")


if __name__ == "__main__":
    main()
