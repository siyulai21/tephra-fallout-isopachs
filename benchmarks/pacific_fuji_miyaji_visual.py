"""Replay the Miyaji (1988) scan locally. Do not redistribute generated article images."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import find_objects, label

from benchmarks.european_airfall import ROOT, read_csv
from benchmarks.pacific_fuji_miyaji import TICKS, layers, link_logs, maps
from benchmarks.pacific_fuji_registration import FRAMES, HISTORY, lake_boundary, receipt

PAGES = {
    3: ("index", (2880, 4060), "2eefe927e3fb75158d9cf4f589bc994181e026f9c90cfcbc8d3128bf4b2941c5"),
    6: ("section", (2848, 4047), "a6f415e0273f72d2a3ef543942e7656b383230c616d72069f5e266c46dfd24ef"),
    11: ("map", (2912, 4072), "ca465065a128c6cf898a18215678c1d2bec6aa233def3a89827da50e660bb882"),
}
CROPS = {
    "yu": ((975, 1210, 2595, 2440), "8dd3cd31d9c1191fb8afb4017ed3c6d3591b7d347b10d2ad8cec73a2bb1836e5"),
    "os": ((360, 2550, 1230, 3640), "92ff9b38b9ca4d8bb91015df2f9b9407a0f396deac7ee9ecd97929d4115408e3"),
    "ho": ((1330, 500, 2590, 1240), "9194e5a946b6fbe2f53121a4925515e2eb6ccb89fcc586074315e6f93ac3f559"),
}
COLORS = {"yu": "#a94008", "s18": "#7e219d", "os": "#0067a5", "ho": "#6d5f40"}
TEAL, RED, GREY = "#008a8a", "#b40024", "#686868"


def extract(paper):
    source = json.loads((HISTORY.parent/"upstream.json").read_bytes())["literature"]["Miyaji (1988)"]
    if sha256(paper.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("Expected the recorded J-STAGE PDF from 10.5575/geosoc.94.433")
    scans = {}
    with TemporaryDirectory() as tmp:
        for page, (name, size, digest) in PAGES.items():
            base = Path(tmp)/name
            run(["pdfimages", "-png", "-f", str(page), "-l", str(page), str(paper), str(base)], check=True)
            with Image.open(f"{base}-000.png") as im:
                image = im.convert("L")
            if image.size != size or sha256(image.tobytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected source pixels on PDF page {page}")
            scans[name] = image
    scans["section"] = scans["section"].transpose(Image.Transpose.ROTATE_270)
    for name, (box, digest) in CROPS.items():
        crop = scans["map"].crop(box)
        if sha256(crop.tobytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected panel pixels for {name}")
        scans[name] = crop
    return scans


def components(scan):
    """Index compact 8-connected black marks, including numeral parts and line ends."""
    ids, _ = label(np.asarray(scan) < 100, np.ones((3, 3), int))
    for j, region in enumerate(find_objects(ids), 1):
        y, x = region
        w, h = x.stop-x.start, y.stop-y.start
        low, high = sorted((w, h))
        if low < 3 or high > 12 or low < .48*high:
            continue
        ys, xs = np.where(ids[region] == j)
        if len(xs) >= .45*w*h:
            yield round(x.start+xs.mean(), 1), round(y.start+ys.mean(), 1), w, h, len(xs)


def verify(scans, marks):
    for panel in CROPS:
        actual = list(components(scans[panel]))
        if panel == "os":
            # Ten additional components are below the bottom neatline.
            if len(actual) != 76 or any(y <= 995 for _, y, *_ in actual[66:]):
                raise ValueError("Recheck the southern margin of the Os panel")
            actual = actual[:66]
        expected = [(float(m["x"]), float(m["y"]), int(m["width"]), int(m["height"]), int(m["pixels"]))
                    for m in marks if (m["panel"], m["origin"]) == (panel, "component")]
        if expected != actual:
            raise ValueError(f"Native mark inventory changed for {panel}")
        for r in marks:
            if (r["panel"], r["origin"]) == (panel, "manual"):
                x, y = int(r["x"]), int(r["y"])
                if scans[panel].crop((x-4, y-4, x+5, y+5)).getextrema()[0] != 0:
                    raise ValueError(f"Blank manual mark at {r['key']}")


def lettering(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def ring(draw, x, y, color, radius=10, width=2):
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color, width=width)


def caption(draw, place, title, color, size=13):
    draw.text(place, title, font=lettering(size), fill=color, stroke_width=2, stroke_fill="white")


def frame_overlay(im, panel, controls):
    """Show independent geodetic controls without fitting an additional adjustment."""
    if panel not in FRAMES:
        return
    frame = FRAMES[panel]
    d = ImageDraw.Draw(im)
    for points in (frame.meridian, frame.parallel, frame.ten_km):
        for x, y in points:
            ring(d, x, y, "#c65806", 7)
    if frame.lake:
        for lon, lat in zip(*lake_boundary()):
            x, y = frame.project(lon, lat)
            d.point((x, y), fill=TEAL)
    for r in controls:
        if r["source_datum"] != "Tokyo" or r["panel"] != panel:
            continue
        a, b = tuple(r["pixel"]), frame.project(*r["reference"])
        d.line([a, b], fill=TEAL, width=2)
        ring(d, *a, RED, 5)
        ring(d, *b, TEAL, 5)


def map_cards(out, scans, marks, controls):
    records = {r["key"]: r for r in maps()}
    for panel in CROPS:
        original = scans[panel]
        image = original.convert("RGB")
        frame_overlay(image, panel, controls)
        draw = ImageDraw.Draw(image)
        for raw in (r for r in marks if r["panel"] == panel):
            number = raw["key"]
            r = records[number]
            x, y = round(float(r["x_px"])), round(float(r["y_px"]))
            color = GREY if not r["literal_cm"] else COLORS[panel]
            if raw["origin"] == "manual":
                color = RED
            ring(draw, x, y, color, 8, 1)
            caption(draw, (x-8, y-21), number[-3:], color, 10)
            # Keep the enlarged source untouched so the centre and leader can be challenged.
            side = 300
            crop = original.crop((x-50, y-50, x+50, y+50)).resize((side, side), Image.Resampling.NEAREST)
            card = Image.new("RGB", (2*side+30, side+88), "white")
            ink = ImageDraw.Draw(card)
            title = f"{number}   ({r['x_px']}, {r['y_px']})   {raw['origin']}   {r['interpretation']}"
            caption(ink, (10, 6), title, color, 14)
            values = [raw["first_cm"] or "-", raw["independent_cm"] or "-", r["literal_cm"] or "-"]
            caption(ink, (10, 30), f"First   {values[0]}     Independent   {values[1]}     Review   {values[2]} cm", GREY, 14)
            card.paste(crop, (10, 60))
            card.paste(crop, (side+20, 60))
            ring(ink, side+20+151, 211, color, 22)
            caption(ink, (10, side+64), "Miyaji 1988, Fig. 5   |   native pixels enlarged 3x   |   local review", GREY, 12)
            card.save(out/(number+".png"))
        image.save(out/(panel+"-marked.png"))


def section_cards(out, scans, controls):
    source = scans["section"].convert("RGB")
    annotated = source.copy()
    plot = ImageDraw.Draw(annotated)
    locator = scans["index"].convert("RGB")
    frame_overlay(locator, "index", controls)
    symbols = ImageDraw.Draw(locator)
    logs = layers()
    link_logs(logs, {r["key"]: r for r in maps()})
    for previous in read_csv(HISTORY/"miyaji-logs.csv"):
        n = int(previous["station"])
        x, y, xc = (int(previous[k]) for k in ("map_x", "map_y", "log_x"))
        ring(symbols, x, y, RED, 13)
        caption(symbols, (x+13, y-28), str(n), RED, 12)
        group = [r for r in logs if r["station"] == n and r["top_px"]]
        # Bracket from outside the printed column. The source crop on the left is unchanged.
        for r in group:
            a, b = int(r["top_px"]), int(r["base_px"])
            color = COLORS[r["layer"]]
            for level in (a, b):
                for x0 in (xc-52, xc+38):
                    plot.line((x0, level, x0+14, level), fill=color, width=2)
            plot.line((xc-52, a, xc-52, b), fill=color, width=2)
        if n == 218:
            caption(plot, (xc-45, 300), "216 + 218", GREY)
        elif n != 216:
            caption(plot, (xc-18, 300), str(n), GREY)
        box = (xc-74, 1030, xc+74, 1880 if n == 683 else 1350)
        size = (444, 3*(box[3]-box[1]))
        card = Image.new("RGB", (922, size[1]+145), "white")
        ink = ImageDraw.Draw(card)
        caption(ink, (10, 8), f"Miyaji 1988, Fig. 3   |   station {n}   |   x = {xc}   |   native pixels enlarged 3x", GREY, 18)
        if n == 218:
            caption(ink, (10, 45), "Same composite column as 216.", GREY, 16)
        for j, r in enumerate(group):
            span = f"y {r['top_px']} to {r['base_px']}   |   {r['low_cm']} to {r['high_cm']} cm"
            match = "   |   "+r["comparison_mark"] if r["comparison_mark"] else ""
            caption(ink, (10, 42+j*24), f"{r['layer']}   |   {span}{match}", COLORS[r["layer"]], 16)
        for left, page in [(10, source), (466, annotated)]:
            card.paste(page.crop(box).resize(size, Image.Resampling.NEAREST), (left, 120))
        card.save(out/f"section-{n}.png")
    for j, y in enumerate(TICKS):
        plot.line((2915, y, 2938, y), fill=RED, width=2)
        caption(plot, (2944, y-9), f"{5-j} m", RED)
    annotated.save(out/"section-marked.png")
    locator.save(out/"index-marked.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, required=True, help="Local J-STAGE paper, 10.5575/geosoc.94.433.")
    parser.add_argument("--out", type=Path, default=ROOT/"results/pacific/miyaji-review")
    parser.add_argument("--check", action="store_true", help="Check pixels and marks without writing images.")
    args = parser.parse_args()
    controls = receipt()["checks"]
    scans = extract(args.paper)
    marks = read_csv(HISTORY/"miyaji-marks.csv")
    verify(scans, marks)
    if not args.check:
        args.out.mkdir(exist_ok=True, parents=True)
        for name, im in scans.items():
            im.save(args.out/(name+"-plain.png"))
        map_cards(args.out, scans, marks, controls)
        section_cards(args.out, scans, controls)


if __name__ == "__main__":
    main()
