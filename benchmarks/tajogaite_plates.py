"""Publish factual location diagrams and optionally check the original licensed plates locally."""
import argparse
from hashlib import sha256
from html import escape
import io
import json
from math import cos, hypot, pi, sin
from pathlib import Path

from benchmarks.european_airfall import read_csv
from benchmarks.tajogaite_airfall import AUDIT, ROOT, SRC

PLATES = AUDIT / "figures"
PDF = ("https://digital.csic.es/bitstream/10261/305910/1/Physical%20Characterization%20of%20"
       "Long-Lasting%20Hybrid%20Eruptions_Bonadonna_PV_Art2022.pdf")
PDF_HASH = "b7abca4fd0dd1fa9bafa575c98686500cc3069f69924ac3b8eacf37386eafb84"
FIGURES = {
    1: dict(offset=49414, length=390067, size=(1989, 2478), page=4, xy=(61.85243, 89.01587),
            sha256="bb2fcfb2b3ad38cbf5bf57c9a8259692459dcffb01858396efe1e60ac696d6c9"),
    4: dict(offset=1111800, length=630405, size=(2063, 2016), page=10, xy=(52.41296, 89.01593),
            sha256="90176d7b412abf71548974d4579b510b454fbbb79128dc981746c7b66c0a2620"),
}
# Fig. 1 maps and Fig. 4a, measured in the original JPEGs. The diagrams
# contain only station facts. No underlying publisher pixels or basemap.
PANELS = {
    "fig1": (1, (0, 0, 1350, 2080), "Fig. 1 · main map"),
    "fig1c": (1, (0, 1770, 742, 2478), "Fig. 1c · southwestern inset"),
    "fig4": (4, (440, 105, 1210, 1490), "Fig. 4a · selected sections"),
}
PITCH = .24  # PDF points per native image pixel


def original(fig, pos=None, half_width=112, half_height=79):
    """Point to the original PDF page. Some PDF viewers ignore viewrect."""
    f = FIGURES[fig]
    result = f"{PDF}#page={f['page']}"
    if pos is None:
        return result
    x, y = pos
    corner = [f["xy"][0] + PITCH * max(0, x - half_width), f["xy"][1] + PITCH * max(0, y - half_height)]
    return result + "&viewrect=" + ",".join(f"{v:.2f}" for v in [*corner, 2*half_width*PITCH, 2*half_height*PITCH])


def sources():
    totals = {r["site"]: r for r in read_csv(SRC / "bonadonna-totals.csv")}
    rows = {r["id"]: r for r in read_csv(AUDIT / "localities.csv")}
    axes = json.loads((AUDIT / "diagnostics.json").read_text())["map_axis_coefficients"]["main_fig1"]
    panels = {k: {} for k in PANELS}
    captions = {}
    for r in read_csv(AUDIT / "outcrop-registration.csv"):
        key = r["map_label"]
        mapping = (float(r["x_pixel"]), float(r["y_pixel"]))
        panel = "fig1" if r["panel"] == "main" else "fig1c"
        panels[panel][key] = mapping
        repeat = None
        if panel == "fig1c":
            repeat = tuple((float(r[col]) - b) / m for col, (m, b) in zip(("easting", "northing"), axes))
        data = dict(plate=panel, map=mapping, repeat=repeat, status=rows[key]["reading"] or "same position",
                    decision=rows[key]["decision"], remark=r["remark"], total="")
        if key in totals:
            section = totals[key]
            dot = (int(section["marker_x"]), int(section["marker_y"]))
            text = (int(section["label_x"]), int(section["label_y"]))
            panels["fig4"][key] = dot
            data.update(spot=dot, caption=text, colour=section["marker"], status="measurement",
                        total=section["thickness_cm"] + " cm")
            if rows[key]["value_cm"] != section["thickness_cm"]:
                raise ValueError("Check the section total on the signed plate")
        captions[key] = data
    return panels, captions


def separation(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return abs(ax-bx) >= aw+bw or abs(ay-by) >= ah+bh


def pointers(marks, box):
    """Greedy placement of outside labels, avoiding all marker cores and earlier labels."""
    xmin, ymin, xmax, ymax = box
    occupied = [(x, y, 11., 11.) for x, y in marks.values()]
    for key, (x, y) in marks.items():
        if not xmin <= x <= xmax or not ymin <= y <= ymax:
            raise ValueError(f"Point outside panel at {key}")
        candidates = []
        for distance in (38, 48, 64, 80, 100, 122, 145):
            for k in range(16):
                a, b = round(x + distance*cos(pi*k/8), 1), round(y + distance*sin(pi*k/8), 1)
                bounds = (a, b, 26, 13)
                if (not xmin + 27 < a < xmax - 27 or not ymin + 14 < b < ymax - 14
                        or not all(separation(bounds, prior) for prior in occupied)):
                    continue
                crossings = 0
                for other, (u, v) in marks.items():
                    t = min(1., max(0., ((u-x)*(a-x)+(v-y)*(b-y)) / distance**2))
                    if key != other and hypot(u-(x+t*(a-x)), v-(y+t*(b-y))) < 8:
                        crossings += 1
                candidates.append((crossings, distance, min(k, abs(k-8), 16-k), k, bounds))
            if candidates and min(candidates)[0] == 0:
                break
        if not candidates:
            raise ValueError(f"Cannot place label for {key}")
        target = min(candidates)[-1]
        occupied.append(target)
        yield key, target[:2]


def diagram(panel, marks, ledger):
    """New, source-coordinate diagram. Pointers run from labels to measured markers."""
    fig, box, title = PANELS[panel]
    xmin, ymin, xmax, ymax = box
    scale = 1.25 if panel == "fig1" else 1.6
    w, h = int((xmax-xmin)*scale), int((ymax-ymin)*scale)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w+80}" height="{h+128}" '
             f'viewBox="0 0 {w+80} {h+128}" font-family="sans-serif">',
             f'<title>Bonadonna et al. 2022, {title}. Station coordinates without the basemap.</title>',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="40" y="33" font-size="24" font-weight="bold" fill="#163855">{title}</text>',
             '<text x="40" y="62" font-size="17" fill="#334d63">Source pixels   •   teal = section total   •   grey = no recovered total</text>',
             f'<g transform="translate(40 94) scale({scale}) translate({-xmin} {-ymin})">']
    for a in range(100*((xmin+99)//100), xmax, 100):
        lines += [f'<path d="M {a} {ymin} V {ymax}" fill="none" stroke="#e1e8ef"/>',
                  f'<text x="{a}" y="{ymin-5}" font-size="12" text-anchor="middle" fill="#526677">{a}</text>']
    for b in range(100*((ymin+99)//100), ymax, 100):
        lines += [f'<path d="M {xmin} {b} H {xmax}" fill="none" stroke="#e1e8ef"/>',
                  f'<text x="{xmin-3}" y="{b+4}" font-size="10" text-anchor="end" fill="#526677">{b}</text>']
    tags = []
    for key, (a, b) in pointers(marks, box):
        x, y = marks[key]
        colour = "#007668" if ledger[key]["total"] else "#465668"
        lines.append(f'<path d="M {x} {y} L {a} {b}" stroke="{colour}" stroke-width="1.2" fill="none"/>')
        tags += [f'<g><title>{key} · {x:g}, {y:g} · {ledger[key]["total"] or "outcrop"}</title>',
                 f'<circle cx="{x}" cy="{y}" r="4" stroke="{colour}" stroke-width="2" fill="white"/>',
                 f'<rect x="{a-22}" y="{b-10}" width="44" height="20" fill="{colour}" rx="3"/>',
                 f'<text x="{a}" y="{b+4.5}" font-size="13" font-weight="bold" text-anchor="middle" fill="white">{key}</text></g>']
    lines += tags + ["</g>", "</svg>"]
    return ("\n".join(lines) + "\n").encode()


def position(p):
    return f"{p[0]:g}, {p[1]:g}"


def published():
    panels, captions = sources()
    diagrams = {PLATES / (name + ".svg"): diagram(name, marks, captions) for name, marks in panels.items()}
    intro = f"""# Bonadonna sections and outcrop positions

[Return to the field audit](README.md) · [Row decisions](localities.csv) · [Registration](outcrop-registration.csv)

Bonadonna et al. (2022), [10.1029/2022JB025302](https://doi.org/10.1029/2022JB025302).
The [original Fig. 1]({original(1)}) on page 4 locates the outcrops.
The [original Fig. 4a]({original(4)}) on page 10 prints nine totals.
The article is © 2022 The Authors, CC BY-NC-ND. The diagrams below use
station identifiers and measured positions only. For the actual print, follow
the position links. PDF viewers that ignore the requested rectangle may open
the full page. The links for the nine totals show both the printed reading
and the symbol at the corresponding section.

[Main map · 35 positions](figures/fig1.svg) ·
[Southwestern inset · 23 positions](figures/fig1c.svg) ·
[Paired Fig. 4a · 9 positions](figures/fig4.svg)

## Reading index

Coordinates give the horizontal and vertical pixel indices in the native JPEG
with the centre of the upper left pixel at zero. A black circle in Fig. 1
marks an outcrop. Rows marked **same position** have a later specimen
identifier at the same position to within symbol precision. Fig. 1c repeats
the orange rectangle. The *main repeat* for each of its 23 marks is a search
position calculated by inverting the main axes. Many of these small dots
touch. Their repeats supply neither new picks nor independent positions.

| ID | Fig. 1 panel | Outcrop centre | Main repeat | Fig. 4a symbol | Printed total | Use |
|---|---|---|---|---|---|---|"""
    body = [intro]
    for key, item in captions.items():
        where = item["map"]
        centre = f"[{position(where)}]({original(1, where)})"
        repeat = ""
        if item["repeat"]:
            p = tuple(round(x, 1) for x in item["repeat"])
            repeat = f"[{position(p)}]({original(1, p)})"
        value = mark = ""
        if item["total"]:
            mark = f"[{item['colour']} · {position(item['spot'])}]({original(4, item['spot'])})"
            value = f"[{item['total']}]({original(4, item['caption'], 85, 60)})"
        name = "main" if item["plate"] == "fig1" else "c"
        body.append(f"| {key} | {name} | {centre} | {repeat} | {mark} | {value} | {item['status'].replace('_', ' ')} |")
    body += ["", "## Reading history", "",
        "On 14 December 2026 UTC the initial reader identified the labels at page scale and checked the original JPEGs at higher magnification. A second reader checked the nine totals, positions based on ticks and inset labels. This confirms legibility. The readings remain provisional pending the detailed source table.", "",
        "| Site | First visual reading | Second visual reading | Reading selected and qualification |",
        "|---|---|---|---|"]
    notes = {"LP24": "An OCR pass added H after 6. The print has a space before cm.",
             "LP26": "The section says 54. The later classification bracket starts at 53.",
             "LP27": "The 190 cm maximum also appears in the text.",
             "LP31": "OCR damaged the site code. Magnification confirms LP31.",
             "LP35": "Da Mommio et al. (2025) identify this as the 182 cm section. See LP64 below.",
             "LP42": "The zero and decimal precede 6. The marker is south of LP45.",
             "LP45": "OCR lost the decimal. The printed decimal between 4 and 5 is clear."}
    for key, item in captions.items():
        if item["total"]:
            value = item["total"]
            body.append(f"| {key} | {value} | {value} | {notes.get(key, 'Named section with a clear cm label.')} |")
    body += ["", "## Crowding and unquantified sites", ""]
    body += [f"- **{key}**  {r['remark']}" for key, r in captions.items() if r["remark"]]
    body += ["", "The Fig. 1 caption calls the enlarged map inset c. The Fig. 3 caption points to inset a for LP35. Its labelled dot is in c. LP35 and LP64 may be interchanged in the small cluster. The LP35 workbook position is independent of this assignment. The Fig. 4a and inset checks favour the northeastern dot for that record. No thickness was transferred to LP64.",
             "", "The six worksheet-only codes are LP2, LP9, LP10, LP16, LP19 and LP20. Their specimen coordinates and layer names are in the [grain-size inventory](grain-size-records.csv).",
             "", "## Replay", "",
             "The [review code](../../../benchmarks/tajogaite_plates.py) extracts the two encoded JPEG streams directly from the signed PDF. This avoids resampling, rotation and PDF crop choices. Fig. 1 is 1989 × 2478 pixels, Fig. 4 is 2063 × 2016. The program verifies central marker colours, including the orange frame crossing LP3. It saves the unaltered JPEGs, numbered local overlays, original-pixel neighbourhoods and threefold nearest-neighbour enlargements. Use a lawfully accessed copy and keep the resulting image adaptations private.", "",
             "```sh", "python -m benchmarks.tajogaite_plates --verify",
             "python -m benchmarks.tajogaite_plates --verify --original /path/to/Bonadonna.pdf --private-output /tmp/tajogaite-check",
             "```", "", f"The original PDF SHA-256 is `{PDF_HASH}`. Byte ranges, JPEG hashes and page geometry are fixed in the script. Each link uses 0.24 PDF points per source pixel.", ""]
    diagrams[AUDIT / "FIGURES.md"] = "\n".join(body).encode()
    return diagrams


def private(pdf, destination):
    from PIL import Image, ImageDraw, ImageFont

    if destination.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Keep local annotated views of the CC BY-NC-ND article outside the repository")
    raw = pdf.read_bytes()
    if sha256(raw).hexdigest() != PDF_HASH:
        raise ValueError("Check the PDF edition in the source record")
    destination.mkdir(parents=True, exist_ok=True)
    panels, captions = sources()
    cards = ['<!doctype html><meta charset="UTF-8"><title>Private reading checks</title>',
             '<style>body{font-family:sans-serif;max-width:1450px;margin:auto}section{border-top:2px solid #445e66;margin:20px 0}img{vertical-align:middle}</style>',
             '<h1>Local reading checks · Bonadonna et al. (2022)</h1>',
             '<p>© 2022 The Authors · CC BY-NC-ND. Keep the overlays and crops private.</p>']
    images = {}
    for fig, spec in FIGURES.items():
        source = raw[spec["offset"]:spec["offset"] + spec["length"]]
        if sha256(source).hexdigest() != spec["sha256"]:
            raise ValueError(f"Inspect Fig. {fig} JPEG stream")
        (destination / f"original-{fig}.jpg").write_bytes(source)
        img = Image.open(io.BytesIO(source)).convert("RGB")
        if img.size != spec["size"]:
            raise ValueError(f"Unexpected Fig. {fig} dimensions")
        images[fig] = img
        margin = 220
        board = Image.new("RGB", (img.width + 2*margin, img.height), "white")
        board.paste(img, (margin, 0))
        draw = ImageDraw.Draw(board)
        font = ImageFont.load_default(size=19)
        points = {k: p for panel, group in panels.items() if PANELS[panel][0] == fig for k, p in group.items()}
        rows = sorted(points.items(), key=lambda kv: kv[1][1])
        for n, (key, (x, y)) in enumerate(rows):
            r, g, b = img.getpixel((round(x), round(y)))
            colour = captions[key]["colour"] if fig == 4 else "black"
            patterns = dict(red=r > 160 and g < 70, blue=b > 140 and r < 55, black=max(r,g,b) < 60)
            if fig == 1 and key == "LP3":
                if not (r > 210 and 90 < g < 166 and b < 45):
                    raise ValueError("LP3 should be crossed by the orange frame")
            elif not patterns[colour]:
                raise ValueError(f"Review central pixel at {key}, Fig. {fig}")
            px = x + margin
            radius = 13 if fig == 1 else 17
            ty = round((n+.5) * img.height / len(rows))
            edge = 200
            draw.text((9, ty-10), f"{key}   {x:g}  {y:g}", font=font, fill="#123d40")
            length = hypot(edge-px, ty-y)
            target = (px + radius*(edge-px)/length, y + radius*(ty-y)/length)
            draw.line((edge, ty, *target), fill="#087c7d", width=1)
            draw.ellipse((px-radius, y-radius, px+radius, y+radius), outline="#00b4a2", width=2)
        board.save(destination / f"annotated-{fig}.png")
        cards.append(f'<p>Fig. {fig} <a href="original-{fig}.jpg">original</a> · <a href="annotated-{fig}.png">annotated</a></p>')
    for key, item in captions.items():
        cards += [f'<section id="{key}"><h2>{key} · {item["status"]}</h2>',
                  f'<p>{escape(item["decision"])} {escape(item["remark"])}</p>']
        readings = [(1, "Outcrop", item["map"])]
        if item["total"]:
            readings.extend([(4, item["colour"]+" marker", item["spot"]), (4, item["total"], item["caption"])])
        for n, (fig, title, (x,y)) in enumerate(readings):
            image = images[fig]
            bounds = (max(0, round(x)-114), max(0, round(y)-80),
                      min(image.width, round(x)+115), min(image.height, round(y)+81))
            crop = image.crop(bounds)
            name = f"{key}-{n}"
            crop.save(destination / f"{name}.png")
            crop.resize((3*crop.width, 3*crop.height), Image.Resampling.NEAREST).save(destination / f"{name}-3x.png")
            cards.append(f'<p>Fig. {fig} · {title} · ({x:g}, {y:g}) · crop {bounds}</p>'
                         f'<img src="{name}.png" alt="native"> <img src="{name}-3x.png" alt="3×">')
        cards.append("</section>")
    (destination / "index.html").write_text("\n".join(cards), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--original", type=Path, help="Optional local PDF, CSIC edition")
    parser.add_argument("--private-output", type=Path, help="Directory outside the repository")
    args = parser.parse_args()
    if bool(args.original) != bool(args.private_output):
        parser.error("--original and --private-output are used together")
    for path, content in published().items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Check the source review at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    if args.original:
        private(args.original, args.private_output)
    print("58 outcrops and 9 section readings checked")
