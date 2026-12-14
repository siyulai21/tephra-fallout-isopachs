"""Numbered source panels and reading sheets for two CC BY field figures.

The self-contained SVGs reuse the exact embedded JPEG without resampling. The
optional --raster command exports JPEG previews with Inkscape and Pillow.
"""
import argparse
import base64
from html import escape
import json
from math import hypot
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

from benchmarks import tajogaite_forest as forest
from benchmarks import tajogaite_romero as romero
from benchmarks.tajogaite_plates import pointers

PLATES = forest.AUDIT / "figures"
DARK = "#123652"
TEAL = "#006760"
VIOLET = "#5f3275"
ROMERO = "© 2022 Jorge E. Romero et al. · doi.org/10.1016/j.jvolgeores.2022.107642 · Figure 6"
MEDINA = "© 2025 Félix Manuel Medina et al. · doi.org/10.1111/jvs.70045 · Figure 1"


def text(x, y, value, size=20, colour=DARK, bold=False, centre=False):
    weight = "bold" if bold else "normal"
    align = "middle" if centre else "start"
    return (f'<text x="{x}" y="{y}" fill="{colour}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{align}">{escape(value)}</text>')


def start(path, title, credit, subtitle, width, height):
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    with Image.open(path) as im:
        w, h = im.size
    return [
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'font-family="DejaVu Sans, sans-serif">',
        f'<title>{title}</title>',
        f'<defs><image id="original" width="{w}" height="{h}" xlink:href="data:image/jpeg;base64,{data}"/></defs>',
        '<rect width="100%" height="100%" fill="#f1f5f7"/>',
        text(40, 52, title, 36, bold=True), text(40, 92, subtitle, 24),
        text(40, 128, credit, 21),
        text(40, 160, "CC BY 4.0 · creativecommons.org/licenses/by/4.0/ · Crops, labels and decisions added for the field audit", 21),
    ]


def pixels(x, y, box, scale):
    """SVG uses pixel corners. Shift by half a source pixel for pixel-centred picks."""
    left, top, w, h = box
    key = f"box-{left}-{top}-{w}-{h}"
    return (f'<g transform="translate({x} {y}) scale({scale})">'
            f'<defs><clipPath id="{key}"><rect x="0" y="0" width="{w}" height="{h}"/></clipPath></defs>'
            f'<g clip-path="url(#{key})"><use xlink:href="#original" transform="translate({-left} {-top})" '
            'image-rendering="pixelated"/></g></g>')


def labelled(x0, y0, box, scale, points):
    left, top, w, h = box
    lines = [pixels(x0, y0, box, scale)]
    marks = {key: (round((x+.5-left)*scale, 2), round((y+.5-top)*scale, 2))
             for key, (x, y, *_) in points.items()}
    lines += [f'<g transform="translate({x0} {y0})">']
    labels = []
    for key, (a, b) in pointers(marks, (0, 0, w*scale, h*scale)):
        x, y = marks[key]
        colour = points[key][-1]
        radius = min(scale*6.5, 16)
        length = hypot(a-x, b-y)
        u, v = x + (a-x)*radius/length, y + (b-y)*radius/length
        for paint, weight in (("white", 4), (colour, 2)):
            lines += [f'<path d="M {u:.1f} {v:.1f} L {a} {b}" stroke="{paint}" stroke-width="{weight}"/>']
            labels += [f'<circle cx="{x}" cy="{y}" r="{radius}" fill="none" stroke="{paint}" stroke-width="{weight}"/>']
        labels += [f'<rect x="{a-23}" y="{b-11}" width="46" height="22" fill="{colour}" rx="4"/>',
                   text(a, b+5.5, key, 16, "white", True, True)]
    return lines + labels + ["</g>"]


def cards(points, y0, cols=6):
    lines = []
    for idx, (key, (x, y, kind, decision, colour)) in enumerate(points.items()):
        x0, y1 = 32 + (idx % cols)*456, y0 + (idx//cols)*302
        # No overprint on the cards. Outside ticks point to the mark.
        left, top = max(0, round(x)-102), max(0, round(y)-37)
        u, v = 14 + 2*(x+.5-left), 46 + 2*(y+.5-top)
        lines += [
            f'<g id="card-{key}" transform="translate({x0} {y1})">',
            '<rect width="436" height="283" rx="10" fill="white"/>',
            text(14, 28, key, 22, colour, True), text(95, 28, f"({x:g}, {y:g}) px", 19),
            pixels(14, 46, (left, top, 204, 75), 2),
            f'<path d="M {u} 36 v 10 M {u} 196 v 10 M 4 {v} h 10 M 422 {v} h 10" stroke="{colour}" stroke-width="3"/>',
            text(14, 232, kind, 19, colour, True),
            text(14, 265, decision, 17),
            "</g>",
        ]
    return lines


def early():
    records = forest.read(forest.AUDIT / "romero-symbols.csv")
    if [r["id"] for r in records] != [f"{k}{i:02}" for k, n in (("G", 51), ("I", 40)) for i in range(1, n+1)]:
        raise ValueError("Unexpected figure components")
    marks = {}
    for r in records:
        other = r["opposite_group"].split()
        if r["id"] == "G45":
            caption = "Legend only"
        elif other:
            caption = "See " + " ".join(other)
        else:
            caption = "No paired inset location"
        marks[r["id"]] = (float(r["x_pixel"]), float(r["y_pixel"]), r["appearance"], caption, DARK)
    stars = json.loads((forest.AUDIT / "romero-registration.json").read_text())["stars"]
    for r in stars:
        caption = "147 cm log · compare LP35" if r["id"] == "SN" else "Sample site · compare R08"
        marks[r["id"]] = (*r["pixel"], "Stratigraphic sample star", caption, VIOLET)
    marks["LOG"] = (620, 56, "San Nicolás · 147 cm", "Alternate exposure or reading", VIOLET)
    height = 4787 + ((len(marks)+5)//6) * 302 + 15
    lines = start(romero.FIG, "Tajogaite · Early deposit and sample sites", ROMERO,
                  "General and inset maps · IDs track connected red marks. Square symbols carry no depth. The 147 cm log is a separate comparison.",
                  2800, height)
    for panel, title, box, top in (("G", "General map · Fig. 6C", (1920, 72, 915, 864), 236),
                                   ("I", "Close-up · Fig. 6C", (1920, 922, 915, 596), 2886)):
        lines += [text(36, top-22, title, 27, bold=True)]
        points = {k: v for k, v in marks.items() if k.startswith(panel)}
        lines += labelled(26, top, box, 3, points)
    lines += [text(36, 4726, "Original pixels · upper left pixel (0, 0) · x to the right, y down · outside ticks indicate each symbol or label", 24),
              text(36, 4761, "Purple cards identify the two star centres in Fig. 6C and the top reading in Fig. 6A. See the separate symbol ledger for overprints.", 22)]
    lines += cards(marks, 4787)
    return ("\n".join(lines + ["</svg>"]) + "\n").encode()


def vegetation():
    marks = {}
    for r in forest.read(forest.AUDIT / "medina-plots.csv"):
        peer = r["possible_repeat"]
        note = "Possible repeat of " + peer if peer else "Field method unresolved"
        marks[r["id"]] = (float(r["marker_x"]), float(r["marker_y"]), "Study plot · " + r["printed"], note, TEAL)
    for r in forest.read(forest.AUDIT / "medina-controls.csv"):
        key = f"V{int(r['ogr_fid']):02}"
        marks[key] = (float(r["x_pixel"]), float(r["y_pixel"]), "Mapped vent · EMSR546",
                      f"MONIT63 eventP · FID {r['ogr_fid']}", DARK)
    if len(marks) != 17:
        raise ValueError("Unexpected plot and vent count")
    lines = start(forest.FIG, "Tajogaite · Six forest plots and registration controls", MEDINA,
                  "Teal marks identify plot labels. The eleven vent locations in navy are registration controls. All six plot depths remain outside the fit.",
                  2800, 3500)
    lines += labelled(27, 194, (0, 505, 1185, 945), 2.3, marks)
    lines += [text(36, 2432, "Original pixels · upper left pixel (0, 0) · x to the right, y down · outside ticks indicate each symbol", 24)]
    lines += cards(marks, 2460)
    return ("\n".join(lines + ["</svg>"]) + "\n").encode()


def build():
    forest.check(forest.FIG, forest.FIG_HASH)
    forest.check(romero.FIG, romero.PIN)
    return {PLATES / "romero-cards.svg": early(), PLATES / "medina-cards.svg": vegetation()}


def raster(path):
    """Optional viewer-independent preview. Retain the source SVG for pixel checks."""
    with TemporaryDirectory() as temp:
        png = Path(temp) / "viewer.png"
        subprocess.run(["inkscape", str(path), "--export-width=1850", f"--export-filename={png}"], check=True)
        with Image.open(png) as image:
            image.convert("RGB").save(path.with_suffix(".jpg"), quality=84, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--raster", action="store_true", help="Export optional JPEG previews using Inkscape")
    args = parser.parse_args()
    if args.verify and args.raster:
        parser.error("Export previews separately from verification")
    for path, data in build().items():
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"Review the visual index at {path}")
        else:
            path.write_bytes(data)
            if args.raster:
                raster(path)
