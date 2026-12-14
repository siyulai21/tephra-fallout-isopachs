"""Draw original, equal-scale local diagrams of the three later Pelée ash sections."""
from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json

from PIL import Image, ImageDraw
import shapely as shp

from benchmarks import martinique_ign as ign
from benchmarks.pelee_may_cards import font
from benchmarks.pelee_may_sources import AUDIT, read
from benchmarks.pelee_outcrops import B_RADIUS, CENTRES, CHECKS, NEW, RANKS, targets

PLOT = AUDIT / "outcrop-comparison.png"
DIGEST = "9bd309e0d7188ffc6103f43d96ecf9d867351243a0d79b68ab6fa25b4e24d178"
DARK, MUTED, GREEN, GOLD = "#172e45", "#475d72", "#006863", "#aa4304"
OCEAN, LAND = "#e0eef4", "#f2f4ed"
SCALE = .3
# Origin, top-left easting and northing, map width. Both panels are 2.4 km tall.
PANELS = {"E": (65, 224, 698000, 1637750, 3500), "W": (1190, 224, 690950, 1636950, 2600)}
LABEL = {
    "E01": (-17, 0, "rm"), "E02": (-17, 0, "rm"), "E03": (-17, 0, "rm"),
    "E04": (-17, 0, "rm"), "E06": (-17, 0, "rm"), "E08": (17, 0, "lm"),
    "E09": (-17, 0, "rm"), "E10": (-17, 0, "rm"), "E11": (-17, 0, "rm"),
    "E12": (-19, -8, "rm"), "E14": (17, 0, "lm"), "W01": (-18, -5, "rm"),
    "W02": (17, 0, "lm"), "W03": (17, 0, "lm"), "W04": (-17, 0, "rm"),
    "W05": (17, 0, "lm"), "W07": (17, 0, "lm"),
}


def point(panel, e, n):
    x, y, left, top, _ = PANELS[panel]
    return round(x+SCALE*(e-left)), round(y+SCALE*(top-n))


def background(pen, panel):
    x, y, left, top, w = PANELS[panel]
    right, lower = point(panel, left+w, top-2400)
    pen.rectangle((x, y, right, lower), fill=OCEAN)
    patch = ign.land().intersection(shp.box(left, top-2400, left+w, top))
    for poly in shp.get_parts(patch):
        if poly.geom_type == "Polygon":
            pen.polygon([point(panel, *en) for en in poly.exterior.coords], fill=LAND,
                        outline="#69887c", width=2)
    pen.rectangle((x, y, right, lower), outline="#acbcc1", width=2)
    for e in range((left//1000+1)*1000, left+w-250, 1000):
        u = point(panel, e, top)[0]
        pen.line((u, y, u, lower), fill="#cfdad7", width=2)
        pen.text((u, lower+23), str(e), fill=MUTED, anchor="mm", font=font(21))
    pen.line((x+25, lower-33, x+175, lower-33), fill=DARK, width=6)
    for u in (x+25, x+175):
        pen.line((u, lower-43, u, lower-26), fill=DARK, width=3)
    pen.text((x+100, lower-65), "500 m", fill=DARK, font=font(20), anchor="mm")
    pen.text((right-16, y+17), f"N {top}", fill=MUTED, font=font(19), anchor="rt")


def draw():
    canvas = Image.new("RGB", (2035, 1180), "white")
    pen = ImageDraw.Draw(canvas)

    def text(x, y, body, size=26, colour=DARK, bold=False, anchor="lm", halo=False):
        pen.text((x, y), body, font=font(size, bold), fill=colour, anchor=anchor,
                 stroke_width=3 if halo else 0, stroke_fill="white")

    text(65, 48, "Pelée   /   Which outcrop could preserve the 1902 ash?", 44, bold=True)
    text(65, 101, "S3 sections (radius 348 m)", 26, GREEN, True)
    text(550, 101, "●  S4 and P5", 26, DARK, True)
    text(860, 101, "■  Added in P5", 26, GOLD, True)
    text(1210, 101, "+  Section centre", 26, GREEN, True)
    text(1600, 101, "◇  MD23 square", 26, MUTED, True)
    for panel, title in (("E", "Eastern slope"), ("W", "Near La Charmeuse")):
        background(pen, panel)
        text(PANELS[panel][0], 181, title, 30, bold=True)
    for name, en in targets().items():
        panel = "W" if name == "B03" else "E"
        u, v = point(panel, *en)
        r = B_RADIUS*SCALE
        pen.ellipse((u-r, v-r, u+r, v+r), outline=GREEN, width=4)
        pen.line((u-11, v, u+11, v), fill=GREEN, width=5)
        pen.line((u, v-11, u, v+11), fill=GREEN, width=5)
        anchor = "lm" if name == "B03" else "rm"
        text(u+(-18 if anchor == "rm" else 18), v, name, 24, GREEN, True, anchor, True)
    x, y = point("E", *json.loads(CHECKS.read_text())["mc_32620"])
    pen.polygon([(x-9,y), (x,y-9), (x+9,y), (x,y+9)], outline=MUTED, width=3)
    text(x+18, y-4, "MC", 23, MUTED, halo=True)
    for row in read(CENTRES):
        if row["edition"] != "P5":
            continue
        k = row["key"]
        x, y = point(k[0], float(row["e_32620"]), float(row["n_32620"]))
        colour = GOLD if k in NEW else DARK
        if k in NEW:
            pen.rectangle((x-8, y-8, x+8, y+8), fill=colour)
        else:
            pen.ellipse((x-8, y-8, x+8, y+8), fill=colour)
        dx, dy, anchor = LABEL.get(k, (17, 0, "lm"))
        text(x+dx, y+dy, row["reading"], 24, colour, True, anchor, True)
    x = 65
    for name in targets():
        candidates = [r for r in read(RANKS) if r["edition"] == "P5" and r["mark"] == name][:2]
        text(x, 1035, name, 25, GREEN, True)
        text(x+82, 1035, "    •    ".join(f"#{r['reading']}  {float(r['grid_m']):.0f} m"
                                      for r in candidates), 25)
        x += 660
    text(65, 1094, "Dots within 1.25 km of a section. Distances to the two nearest P5 dots. "
         "Circles show printed footprints. None establishes site identity.", 23, MUTED)
    text(65, 1140, "North up  ·  UTM 20N, metres  ·  Michaud-Dubuy et al. (2023, 2025), "
         "Carazzo et al. (2025)  ·  High-water line © IGN, BD TOPO® D972, 15 June 2026.", 22, MUTED)
    output = io.BytesIO()
    canvas.save(output, format="PNG")
    return output.getvalue()


def run(verify=False):
    if verify:
        if sha256(PLOT.read_bytes()).hexdigest() != DIGEST:
            raise ValueError(f"Unrecognized plot {PLOT.name}")
        if draw() != PLOT.read_bytes():
            raise ValueError("Rendering differs from the reviewed edition")
    else:
        PLOT.write_bytes(draw())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
