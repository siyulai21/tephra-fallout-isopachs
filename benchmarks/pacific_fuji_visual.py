"""Make original-pixel review cards for every Takada & Kobayashi (2007) Fig. 3 section."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
from PIL import Image, ImageDraw, ImageFont

from benchmarks.pacific_fuji import CASES, ROOT, read_csv
from benchmarks.pacific_fuji_sources import FOLDER, source_hashes
from benchmarks.pacific_fuji_trenches import LABEL, PICKS, STATIONS, scale, trench_checks

DESTINATION = FOLDER / "section-review"
ORIGINALS = {"A": "figure-3-left.jpeg", "B": "figure-3-right.jpeg"}
# (Detailed figure, native x range, number of rows to show). Charts with a prose
# or table thickness need only the Fig. 3 panel except for the disputed readings.
DETAILS = {
    "A03": (6, 0, 225, 416), "A04": (7, 741, 954, 270),
    "A05": (7, 0, 197, 480), "A06": (7, 490, 704, 468),
    "A07": (8, 0, 220, 444), "A08": (9, 0, 230, 433),
    "A09": (10, 0, 182, 425), "B01": (12, 0, 225, 361),
    "B02": (13, 0, 173, 421), "B06": (16, 0, 174, 403), "B07": (17, 0, 182, 423),
}
# Literal unit assignments, including those changed after 2007.
LITERALS = {
    "A01": "Os", "A02": "Os", "A03": "Yu-2, Os", "A04": "Yu-2, S-18",
    "A05": "Yu-2 (mixed)", "A06": "Yu-2", "A07": "Yu-2, S-11", "A08": "Yu-2, S-18?, S-11",
    "A09": "Yu-2, S-18?", "B01": "Yu-2, S-18", "B02": "Yu-2, S-18", "B03": "Yu-2, S-18",
    "B06": "Yu-2, A or D", "B07": "Yu-2, S-18",
}
NAVY, LIGHT, GRAY = "#142f48", "#e9f2f5", "#38566a"
COLOUR = {"Kng": "#006876", "Msd": "#a44219", "Syk": "#4853a0"}


def verify_pdf(path):
    """Optional, offline provenance check of the original GSJ paper and the preserved windows."""
    manifest = json.loads((FOLDER/"upstream.json").read_bytes())
    if sha256(path.read_bytes()).hexdigest() != manifest["literature"]["Takada and Kobayashi (2007)"]["sha256"]:
        raise ValueError("Check the paper version before comparing diagrams")
    with TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-j", "-f", "6", "-l", "20", str(path), tmp+"/image"], check=True)
        files = {sha256(p.read_bytes()).hexdigest(): p for p in Path(tmp).glob("*.jpg")}
        for name, source in manifest["sections"].items():
            original = Image.open(files[source["stream_sha256"]]).convert("RGB")
            target = Image.open(FOLDER/name).convert("RGB")
            if original.size != (source["orig_width"], source["orig_height"]):
                raise ValueError("Check the original panel dimensions")
            crops = source["native_windows"]
            if crops:
                panel = Image.new("RGB", target.size, "white")
                for window in crops if isinstance(crops[0], list) else [crops]:
                    panel.paste(original.crop(window), window[:2])
            else:
                panel = original
            if panel.size != target.size or panel.tobytes() != target.tobytes():
                raise ValueError(f"The plotted chart differs from {name}")


@lru_cache(maxsize=12)
def face(size, bold):
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path())/"fonts/ttf"/filename), size,
                              layout_engine=ImageFont.Layout.BASIC)


def text(draw, x, y, message, size=19, *, colour=NAVY, bold=False, middle=False):
    draw.text((x, y), message, font=face(size, bold), fill=colour, anchor="mt" if middle else "lt")


def para(draw, x, y, message, width):
    line = ""
    for word in message.split():
        joined = (line+" "+word).strip()
        if face(19, False).getlength(joined) > width:
            text(draw, x, y, line)
            y += 26
            line = word
        else:
            line = joined
    if line:
        text(draw, x, y, line)
        y += 26
    return y


def marked_panel(side):
    original = Image.open(FOLDER/ORIGINALS[side]).convert("RGB")
    sheet = Image.new("RGB", (original.width, original.height+98), "white")
    draw = ImageDraw.Draw(sheet)
    draw.rectangle((0, 0, sheet.width, 63), fill=LIGHT)
    sheet.paste(original, (0, 64))
    for key, (_, _, _, x, _) in STATIONS.items():
        if key[0] != side:
            continue
        text(draw, x, 10, key, 18, bold=True, middle=True)
        draw.line((x, 34, x, 52), fill=NAVY, width=2)
        draw.polygon([(x-5, 52), (x+5, 52), (x, 62)], fill=NAVY)
    text(draw, 14, sheet.height-24, "GSJ / AIST    •    Takada & Kobayashi (2007)    •    Fig. 3"+side+
         "    •    Original scale, margin IDs added", 14, colour=GRAY)
    return sheet


def crop(sheet, path, box, x, y):
    original = Image.open(path).convert("RGB")
    if not (0 <= box[0] < box[2] <= original.width and 0 <= box[1] < box[3] <= original.height):
        raise ValueError("Review chart crop")
    snippet = original.crop(box)
    snippet = snippet.resize((snippet.width*2, snippet.height*2), Image.Resampling.NEAREST)
    sheet.paste(snippet, (x, y))
    return x+snippet.width, y+snippet.height


def marker(draw, x, y, colour):
    draw.polygon([(x+3, y), (x+12, y-5), (x+12, y+5)], fill=colour)
    draw.line((x+12, y, x+25, y), width=2, fill=colour)


def card(key, rows, readings):
    station, name, _, x, section = STATIONS[key]
    side = key[0]
    sheet = Image.new("RGB", (1480, 1220), "white")
    draw = ImageDraw.Draw(sheet)
    draw.rectangle((0, 0, 1480, 88), fill=NAVY)
    text(draw, 32, 21, key+"    "+station+"    /    "+name, 30, colour="white", bold=True)
    source = section if section == "Fig. 3" else "§"+section
    header = f"Takada & Kobayashi (2007)   •   {source}   •   Fig. 3{side}   •   Native column x = {x} px"
    if key == "A03":
        header += "   •   Drawn as 021108-3"
    text(draw, 33, 60, header, 17, colour="white")
    left = max(0, x-65)
    text(draw, 32, 117, "Fig. 3   /   Overview", 20, bold=True)
    first, height = crop(sheet, FOLDER/ORIGINALS[side], (left, 0, left+123, 393), 32, 171)
    centre = 33+2*(x-left)
    draw.polygon([(centre-7, 148), (centre+7, 148), (centre, 165)], fill=NAVY)
    px = 360
    right = px
    if key in DETAILS:
        fig, a, b, length = DETAILS[key]
        text(draw, px, 117, f"Fig. {fig}   /   Detail", 20, bold=True)
        right, base = crop(sheet, FOLDER/f"column-{fig}.png", (a, 0, b, length), px, 171)
        height = max(height, base)
    margin = 916 if key in DETAILS else 392
    width = sheet.width-margin-35
    text(draw, margin, 117, "Fall beds under review", 20, bold=True)
    y = 163
    if rows:
        exemplar = next(iter(rows.values()))
        text(draw, margin, y, exemplar["id"]+"   /   "+exemplar["longitude"]+"° E, "+exemplar["latitude"]+"° N",
             18, colour=GRAY, bold=True)
        y += 33
    if key in LITERALS:
        y = para(draw, margin, y, "2007 labels    "+LITERALS[key], width)+18
    for _, _, label, unit, _, _ in CASES.values():
        row = rows.get(unit, {})
        if not (row.get("reading") or row.get("kind")):
            continue
        if row["kind"] == "interval":
            verdict = f'Accept {row["value_cm"]}–{row["upper_cm"]} cm from contacts'
        elif row["kind"] == "measurement":
            verdict = f'Accept {row["value_cm"]} cm from OFR 702'
        else:
            verdict = "Hold"
            if row["source_value_cm"]:
                verdict += f' the OFR 702 value of {row["source_value_cm"]} cm'
        colour = COLOUR[unit]
        text(draw, margin, y, f"{label}    /    {verdict}", 20, colour=colour, bold=True)
        y += 31
        if (key, unit) in PICKS:
            panel, cx, top, base, t3, b3 = PICKS[key, unit]
            reading = readings[key, LABEL[unit]]
            for edge, edge3 in [(top, t3), (base, b3)]:
                for coordinate in edge if isinstance(edge, tuple) else (edge,):
                    marker(draw, right, 172+round(2*coordinate), colour)
                for coordinate in edge3 if isinstance(edge3, tuple) else (edge3,):
                    marker(draw, first, 172+round(2*coordinate), colour)
            ticks = scale(panel)["px_per_m"]
            text(draw, margin, y, f"Detail   x {cx}   y {top} → {base} px   /   {ticks:.2f} px/m", 16, colour=GRAY)
            text(draw, margin, y+24, f"Fig. 3    x {reading['summary_x']}   y {t3} → {b3} px   /   {scale(side)['px_per_m']:.2f} px/m",
                 16, colour=GRAY)
            lo, hi = reading["graphic_min_cm"], reading["graphic_max_cm"]
            cm = f"{lo:.1f}" if lo == hi else f"{lo:.1f}–{hi:.1f}"
            text(draw, margin, y+48, f"Nominal graphic thickness   {cm} cm", 17, colour=GRAY)
            y += 80
        summary = row["decision"].removesuffix(" Endpoints include contact and graphic-scale uncertainty.")
        y = para(draw, margin, y, summary, width)+20
    if key not in LITERALS:
        y = para(draw, margin, y, "This section supplies no separate measurement for the three target falls. "
                 "The lack of a labelled bed gives no numerical detection threshold.", width)
    height = max(height, y)+30
    if height+54 > sheet.height:
        raise ValueError(f"Text overflow in {key}")
    draw.rectangle((0, height, sheet.width, height+54), fill=LIGHT)
    text(draw, 31, height+18, "GSJ / AIST   •   DOI 10.9795/bullgsj.57.329   •   2× nearest-neighbour sections   •   "
         "Depth in metres increases downwards   •   Pointers mark picked contacts", 16, colour=GRAY)
    return sheet.crop((0, 0, sheet.width, height+54))


def sheets():
    source_hashes()
    for side in ORIGINALS:
        yield "fig-3"+side+".png", marked_panel(side)
    grouped = {k: {} for k in STATIONS}
    for slug, (_, _, _, unit, _, _) in CASES.items():
        for row in read_csv(ROOT/"data/audits"/slug/"localities.csv"):
            if key := row["trench"]:
                if unit in grouped[key] or row["site_id"].replace("'", "′") != STATIONS[key][0]:
                    raise ValueError(f"Conflicting station key at {key}")
                grouped[key][unit] = row
    readings = {(r["key"], r["label"]): r for r in trench_checks()}
    for key, rows in grouped.items():
        if (key in LITERALS) != any(r["kind"] or r["reading"] for r in rows.values()):
            raise ValueError(f"Review 2007 labels at {key}")
        yield key+".png", card(key, rows, readings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Reproduce the rendered cards and compare RGB pixels.")
    parser.add_argument("--paper", type=Path, help="Also check published windows against the original PDF via pdfimages.")
    args = parser.parse_args()
    if args.paper:
        verify_pdf(args.paper)
    if not args.verify:
        DESTINATION.mkdir(exist_ok=True)
    for name, img in sheets():
        path = DESTINATION/name
        if args.verify:
            old = Image.open(path).convert("RGB")
            if old.size != img.size or old.tobytes() != img.tobytes():
                raise ValueError(f"Review original pixels and lettering at {path}")
        else:
            img.save(path)


if __name__ == "__main__":
    main()
