"""Same-site preserved-bed predictions under two deletion designs in St Vincent."""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import gzip
import io
import math
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont
import shapely

from benchmarks.st_vincent_crater import XY
from benchmarks.st_vincent_geographic_sources import OUT
from benchmarks.st_vincent_shoreline import MASK, project
from benchmarks.st_vincent_sources import VENT

PATH = OUT / "holdouts.png"
INK, SUB, SEA, LAND, LINE = "#182d3d", "#455d70", "#e6f1f6", "#f3f0e6", "#789fa9"
GEO, QUAD = "#00675e", "#795097"
PALETTE = ("#a3351f", "#e08743", "#819197", "#5793c2", "#143e82")
SIDE = 510
ORIGIN = (685500, 1481200)
SCALE = SIDE/20000


@lru_cache(maxsize=None)
def font(size, bold=False):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf" / face), size)


def text(pen, x, y, label, size=24, colour=INK, bold=False, anchor="lm"):
    pen.text((x, y), label, font=font(size, bold), fill=colour, anchor=anchor)


def pixel(e, n):
    return round((e-ORIGIN[0])*SCALE), round((ORIGIN[1]-n)*SCALE)


def background():
    island = project(shapely.from_geojson(gzip.decompress(MASK.read_bytes())))
    image = Image.new("RGB", (SIDE, SIDE), SEA)
    pen = ImageDraw.Draw(image)
    for part in island.geoms:
        pen.polygon([pixel(x, y) for x, y in part.exterior.coords], fill=LAND, outline=LINE, width=2)
        for hole in part.interiors:
            pen.polygon([pixel(x, y) for x, y in hole.coords], fill=SEA)
    return image


def point(pen, x, y, colour, outside, diamond=False, size=8):
    if outside:
        r = size+4
        pen.ellipse((x-r, y-r, x+r, y+r), outline=INK, fill="white", width=3)
    if diamond:
        pen.polygon(((x-size, y), (x, y-size), (x+size, y), (x, y+size)), fill=colour,
                    outline="white", width=1)
    else:
        pen.ellipse((x-size, y-size, x+size, y+size), fill=colour, outline="white", width=1)


def panel(base, rows):
    layer = base.copy()
    pen = ImageDraw.Draw(layer)
    for r in sorted(rows, key=lambda v: int(v["cover95"]), reverse=True):
        x, y = pixel(*XY.transform(float(r["lon"]), float(r["lat"])))
        if not (14 <= min(x, y) and max(x, y) < SIDE-14):
            raise ValueError("A field site would be clipped")
        ratio = float(r["bed_cm"])/float(r["observed_cm"])
        colour = PALETTE[sum([ratio >= .25, ratio >= .5, ratio > 2, ratio > 4])]
        point(pen, x, y, colour, r["cover95"] == "0")
    x, y = pixel(*VENT)
    pen.polygon([(x, y-11), (x-11, y+9), (x+11, y+9)], fill=INK, outline="white", width=2)
    pen.rounded_rectangle((12, 12, 164, 64), radius=5, fill="white")
    text(pen, 88, 31, "5 km", 19, INK, True, "mm")
    pen.line((24, 51, 24+round(5000*SCALE), 51), fill=INK, width=5)
    pen.rectangle((0, 0, SIDE-1, SIDE-1), outline=LINE, width=2)
    return layer


def series(pen, start, unit, selected, ids):
    data = {(r["design"], int(r["sample"])): r for r in selected if r["unit"] == unit}
    top, step, spacing = 998, 32, 91
    def axis(value):
        return round(start+555+spacing*value)
    text(pen, start, 943, unit, 27, INK, True)
    for i, num in enumerate(ids):
        if not i % 2:
            y = top+i*step
            pen.rectangle((start-7, y-step//2, start+1044, y+step//2), fill="#f2f5f7")
    low, high = top-step//2, top+step*(len(ids)-1)+step//2
    pen.rectangle((axis(-1), low, axis(1), high), fill="#e0eee7")
    for value in range(-5, 6):
        x = axis(value)
        pen.line((x, low, x, high), fill=INK if value == 0 else "#bdcbd3", width=2 if value == 0 else 1)
        label = str(2**value) if value >= 0 else "1/"+str(2**-value)
        text(pen, x, 944, label, 21, INK, value == 0, "mm")
    for i, num in enumerate(ids):
        y = top+i*step
        text(pen, start+44, y, str(num), 21, SUB, True, "rm")
        a, b = data["geographic", num], data["quadrants", num]
        left, right = (math.log2(float(row["bed_cm"])/float(row["observed_cm"])) for row in (a, b))
        if max(abs(left), abs(right)) > 5:
            raise ValueError("Paired forecast beyond plot extent")
        x1, x2 = axis(left), axis(right)
        pen.line((x1, y-3, x2, y+3), fill="#627a8b", width=2)
        point(pen, x1, y-3, GEO, a["cover95"] == "0", size=8)
        point(pen, x2, y+3, QUAD, b["cover95"] == "0", diamond=True, size=10)


def draw():
    with (OUT / "predictions.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["design"] != "distal"]
    canvas = Image.new("RGB", (2220, 1580), "white")
    pen = ImageDraw.Draw(canvas)
    text(pen, 46, 54, "St Vincent   /   Which sites does each holdout miss?", 47, INK, True)
    text(pen, 49, 111, "Each mark compares the predicted preserved-bed median with the measured thickness. "
         "Every site is tested once per design. Grid north is up.", 25, SUB)
    for i, tag in enumerate(("Below ¼", "¼ to ½", "½ to 2", "2 to 4", "Above 4")):
        point(pen, 61+i*199, 167, PALETTE[i], False, size=10)
        text(pen, 87+i*199, 167, tag, 23)
    point(pen, 1081, 167, PALETTE[2], True, size=9)
    text(pen, 1110, 167, "Observed outside 95% interval", 23)
    pen.polygon(((1606, 154), (1594, 177), (1618, 177)), fill=INK)
    text(pen, 1630, 167, "Origin", 23)
    text(pen, 1838, 167, "Nearby marks overlap", 23, SUB)

    base = background()
    sw = []
    for i, (unit, design) in enumerate((("U1", "geographic"), ("U1", "quadrants"),
                                        ("U2", "geographic"), ("U2", "quadrants"))):
        selected = [r for r in rows if r["design"] == design and r["unit"] == unit]
        x = 45+i*540
        label = "Geographic" if design == "geographic" else "Quadrants"
        if label == "Quadrants":
            sw.append({int(r["sample"]) for r in selected if r["fold"] == "2"})
        n = sum(r["cover95"] == "0" for r in selected)
        text(pen, x, 233, unit+"   "+label, 26, INK, True)
        text(pen, x+SIDE, 233, f"{n} / {len(selected)} missed", 22, SUB, anchor="rm")
        canvas.paste(panel(base, selected), (x, 267))
    pen.line((45, 811, 2175, 811), fill="#c2d2da", width=2)
    text(pen, 49, 862, "Fifteen shared southwest sites", 34, INK, True)
    text(pen, 732, 862, "Prediction divided by observation", 25, SUB)
    point(pen, 1371, 862, GEO, False, size=10)
    text(pen, 1397, 862, "Geographic", 23, GEO, True)
    point(pen, 1630, 862, QUAD, False, diamond=True, size=13)
    text(pen, 1656, 862, "Quadrants", 23, QUAD, True)
    text(pen, 1907, 862, "S1 numbers", 23, SUB)
    ids = sorted(set.intersection(*sw))
    if len(ids) != 15:
        raise ValueError("Unexpected southwest overlap")
    series(pen, 55, "U1", rows, ids)
    series(pen, 1153, "U2", rows, ids)
    text(pen, 49, 1500, "Counts give point records, before weighting by block. "
         "The green band spans factors of ½ to 2. The same stations can be tested from different training sets.", 22, SUB)
    text(pen, 49, 1545, "St Vincent   •   WGS84 / UTM 20N   •   © ESA WorldCover project 2020 / Contains modified "
         "Copernicus Sentinel data (2020) processed by ESA WorldCover consortium   •   CC BY 4.0", 21, SUB)
    stream = io.BytesIO()
    canvas.save(stream, "PNG", compress_level=9)
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    if parser.parse_args().write:
        PATH.write_bytes(draw())
    elif PATH.read_bytes() != draw():
        raise ValueError("Stored holdout comparison differs")
