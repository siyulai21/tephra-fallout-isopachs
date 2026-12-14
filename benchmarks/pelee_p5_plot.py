"""An original comparison of all Pelée P5 range omissions and possible origins."""
from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json

import numpy as np
from PIL import Image, ImageDraw

from benchmarks.pelee_may_cards import font
from benchmarks.pelee_may_sources import read
from benchmarks.pelee_p5_range import AUDIT, MINIMA, POINTS, SUMMARY, primary

IMAGE = AUDIT / "range-comparison.png"
SHA = "eba82be6591a6aaba1c650a4920dc43cd98eabe9be1465cef6e0e1c2b1a2f22b"
DARK, MUTED, TEAL, RUST = "#142d46", "#516378", "#007266", "#ae440e"
BACKGROUND = "#edf1f4"
AXIS = (696950, 1638450)
SIZE = (600, 600)


def feasible(plate, include, width):
    table = {r["site"]: float(r["distance_km"])*1000 for r in primary()}
    e = AXIS[0]+np.arange(SIZE[0])[None, :]+.5
    n = AXIS[1]-np.arange(SIZE[1])[:, None]-.5
    mask = np.ones(SIZE, bool)
    for row in read(POINTS):
        if row["reading"] != "anchor" or row["plate"] != plate or row["scope"] != "range":
            continue
        if not include and row["site"] == "229":
            continue
        d = np.hypot(e-float(row["e_32620"]), n-float(row["n_32620"]))
        mask &= np.abs(d-table[row["site"]]) <= width
    return mask


def draw():
    canvas = Image.new("RGB", (2110, 1290), "white")
    pen = ImageDraw.Draw(canvas)

    def text(x, y, body, size=26, colour=DARK, bold=False, anchor="lm", halo=False):
        pen.text((x, y), body, fill=colour, font=font(size, bold), anchor=anchor,
                 stroke_width=3 if halo else 0, stroke_fill="white")

    text(58, 53, "Pelée P5    /    How much distance error would a common origin require?",
         42, bold=True)
    text(59, 115, "All 12 reported distances and each single omission. Even without site 229, "
         "rounding to the nearest 0.1 km cannot explain the discrepancy.", 26, MUTED)
    text(60, 198, "Minimum common half-width   ·   metres", 31, bold=True)
    text(1230, 198, "Origins allowed by the main readings", 31, bold=True)
    cols = [("anchor", "horizontal"), ("fill", "horizontal"), ("anchor", "slant")]
    plates = ["F2", "S1"]
    names = ["Main", "Bright fill", "Slant"]
    minima = {(r["plate"], r["reading"], r["geometry"], r["omitted"]): float(r["upper_m"])
              for r in read(MINIMA)}
    for c, group in enumerate(names):
        x = 270+292*c
        text(x+143, 265, group, 27, DARK, True, "mm")
        for i, title in enumerate(plates):
            text(x+71+144*i, 316, title, 23, MUTED, True, "mm")
    text(60, 316, "Site omitted", 24, MUTED)
    for i, code in enumerate(["none", *(r["site"] for r in primary())]):
        y = 369+54*i
        colour = TEAL if code == "229" else DARK
        text(60, y, "None" if not i else code, 26, colour, True)
        for j, (reading, geometry) in enumerate(cols):
            for k, plate in enumerate(plates):
                x = 270+292*j+144*k
                width = minima[plate, reading, geometry, code]
                fill = "#ccece6" if code == "229" else "#f9dfca" if not i else BACKGROUND
                pen.rectangle((x, y-24, x+139, y+24), fill=fill)
                text(x+70, y, f"{width:.1f}", 25, colour, not i or code == "229", "mm")
    # Display-only 1 m grid. Existence and component counts use the continuous test.
    m = np.full((600, 600, 3), [246, 248, 249], dtype=np.uint8)
    for include, width, common, one in ((True, 250, [200,96,30], [242,185,141]),
                                        (False, 75, [0,126,112], [126,203,190])):
        a, b = (feasible(p, include, width) for p in plates)
        m[a | b] = one
        m[a & b] = common
    x0, y0 = 1314, 273
    canvas.paste(Image.fromarray(m), (x0, y0))
    pen.rectangle((x0, y0, x0+600, y0+600), outline="#c6d3db", width=2)
    for u in (50, 250, 450):
        pen.line((x0+u, y0, x0+u, y0+600), fill="#c6d3db")
        text(x0+u, y0+627, str(AXIS[0]+u), 22, MUTED, False, "mm")
    for v in (50, 250, 450):
        pen.line((x0, y0+v, x0+600, y0+v), fill="#c6d3db")
        text(x0+614, y0+v, str(AXIS[1]-v), 22, MUTED)
    labels = {"S1-box": "S1 box", "S1-fill": "S1 fill", "F2-box": "F2 box",
              "F2-fill": "F2 fill", "modern-IGN": "IGN volcano"}
    markers = json.loads(SUMMARY.read_text())["reference_epsg32620"]
    for k, (e, n) in markers.items():
        x, y = x0+e-AXIS[0], y0+AXIS[1]-n
        if k == "modern-IGN":
            pen.rectangle((x-7, y-7, x+7, y+7), fill=DARK)
        else:
            pen.ellipse((x-7, y-7, x+7, y+7), fill=DARK)
        if k.startswith("F2-"):
            text(x-16, y, labels[k], 22, DARK, True, anchor="rm", halo=True)
        else:
            text(x+16, y, labels[k], 22, DARK, True, halo=True)
    text(1230, 953, "■   All sites, ±250 m", 26, RUST, True)
    text(1615, 953, "■   Omit 229, ±75 m", 26, TEAL, True)
    text(1230, 1004, "Dark areas satisfy both plates. Light areas satisfy one.", 23, MUTED)
    text(1230, 1045, "North up  ·  WGS 84 / UTM 20N  ·  metres  ·  1 m display grid", 23, MUTED)
    pen.line((59, 1090, 2040, 1090), fill="#c6d3db", width=2)
    text(59, 1130, "F2 and S1 are the main and supplementary maps. Main uses visually identified centres. "
         "Bright fill uses the centre of the visible white area.", 24)
    text(59, 1181, "Slant assumes a 1,400 m source. Box and fill mark alternative summit readings. "
         "The coloured regions test consistency and cannot locate the paleo-vent.", 24)
    text(59, 1238, "Carazzo et al. (2025), Fig. 2, Table S1, Fig. S1  ·  doi:10.1016/j.jvolgeores.2025.108295"
         "  ·  Modern point © IGN, BD TOPO® D972, 15 June 2026", 22, MUTED)
    out = io.BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    if parser.parse_args().verify:
        if sha256(IMAGE.read_bytes()).hexdigest() != SHA or draw() != IMAGE.read_bytes():
            raise ValueError("Plot changed. Review rendering and data")
    else:
        IMAGE.write_bytes(draw())
