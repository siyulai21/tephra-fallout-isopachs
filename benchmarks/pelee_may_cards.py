"""Original position diagram and optional private original-scale reading cards."""
from __future__ import annotations

import argparse
from hashlib import sha256
import html
import io
from math import hypot
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import shapely as shp

from benchmarks import martinique_ign as ign
from benchmarks import pelee_may_map as registration
from benchmarks.pelee_may_sources import (
    AUDIT, CITIES, DOI, HEIGHT, ROOT, SHA, WIDTH, centre, crosscheck, encoded_csv,
)

INDEX = AUDIT / "mark-index.csv"
LOCATOR = AUDIT / "locator.png"
LOCATOR_SHA256 = "a4f24ef14f529ae607044159165b6a5a6a97657f04171110c5d292470b2997ac"
COLOURS = dict(H="#54217c", B="#006461", V="#a0350a", D="#35485a", F="#35485a", A="#35485a")
FONT = Path(matplotlib.get_data_path()) / "fonts/ttf"


def font(size, bold=False):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT / face), size)


def _text(key, row):
    if key in CITIES:
        return CITIES[key][0]
    return row["native_cm"] + " cm" if key != "V01" else "Summit"


def index():
    marks, readings = crosscheck()
    rows = []
    for key, mark in marks.items():
        px, py = centre(mark)
        # Give each crop enough context for labels, neighbours and leaders.
        x0, y0 = round(px) - 227, round(py) - 176
        x1, y1 = x0 + 455, y0 + 353
        if min(x0, y0) < 0 or x1 > WIDTH or y1 > HEIGHT:
            raise ValueError("Truncated S3 inspection area")
        r = readings.get(key, {})
        rows.append(dict(mark=key, role=registration.geometry(key[0]), label=_text(key, r),
                         x_px=f"{px:.5f}", y_px=f"{py:.5f}",
                         left_px=x0, top_px=y0, right_exclusive=x1, bottom_exclusive=y1,
                         note=r.get("inspection", "Cartographic reference only")))
    return rows


def _layout(rows, yscale, height, spacing):
    """Two side indexes sorted in reading order, preserving every mark."""
    def is_left(row):
        return float(row["x_px"]) < 1840 and row["mark"] not in ("D01", "B01", "B02")

    ordered = []
    for left in (True, False):
        side = sorted((r for r in rows if is_left(r) == left),
                      key=lambda r: float(r["y_px"]))
        anchor = 0
        for i, row in enumerate(side):
            y = max(round(float(row["y_px"]) * yscale), anchor + spacing)
            y = min(height - (len(side) - i) * spacing, y)
            if y <= anchor:
                raise ValueError("S3 margin labels exceed the page")
            ordered.append((row, left, y))
            anchor = y
    return ordered


def _leader(draw, start, end, radius, colour, width, key, scale):
    x, y = start
    u, v = end
    # Clear H06 below the summit pointer and B01 above B02.
    offsets = {"V01": (-180, -65), "B02": (125, 56)}
    if key in offsets:
        dx, dy = offsets[key]
        x, y = u + round(scale * dx), v + round(scale * dy)
        draw.line((*start, x, y), fill=colour, width=width)
    # Stop outside the symbol.
    dist = hypot(u - x, v - y)
    draw.line((x, y, round(u + radius * (x - u) / dist),
               round(v + radius * (y - v) / dist)), fill=colour, width=width)


def locator():
    """No source imagery. Use a new IGN shoreline with the registered centres."""
    rows = index()
    scale, pad, top = 0.42, 364, 185
    width, height = round(scale * WIDTH), round(scale * HEIGHT)
    base = Image.new("RGB", (width + 2 * pad, height + top + 152), "white")
    pen = ImageDraw.Draw(base)
    dark, grey, muted = "#17384b", "#d4e1e3", "#526a75"
    pen.text((42, 28), "Montagne Pelée    /    2–3 May 1902", font=font(47, True), fill=dark)
    pen.text((43, 98), "S3 symbol inventory      •      23 historical estimates      •      "
             "3 later sections      •      10 reference symbols", font=font(30), fill=dark)
    east, north = map(registration.fit, registration.axes())
    for poly in ign.land().geoms:
        x, y = shp.get_coordinates(poly).T
        lon, lat = ign.TO_LL.transform(x, y)
        e, n = registration.GRID.transform(lon, lat)
        u = np.rint(scale * ((e - east.intercept) / east.slope)) + pad
        v = np.rint(scale * ((n - north.intercept) / north.slope)) + top
        pen.polygon(list(zip(u, v, strict=True)), fill="#e3ebe4", outline="#7c9987", width=2)
    for p, metres in registration.axes()[0]:
        x = pad + round(p * scale)
        pen.line((x, top, x, top + height), fill=grey, width=2)
        pen.text((x, top), str(metres), fill=muted, font=font(23), anchor="ma")
    for p, metres in registration.axes()[1]:
        y = top + round(p * scale)
        pen.line((pad, y, pad + width, y), fill=grey, width=2)
        pen.rectangle((pad + width - 129, y - 12, pad + width - 13, y + 12), fill="white")
        pen.text((pad + width - 18, y), str(metres), fill=muted, font=font(23), anchor="rm")
    pen.rectangle((pad, top, pad + width, top + height), outline=grey, width=2)
    for row, left, yy in _layout(rows, scale, height, 48):
        code = row["mark"]
        colour = COLOURS[code[0]]
        u = pad + round(scale * float(row["x_px"]))
        v = top + round(scale * float(row["y_px"]))
        y = yy + top
        start = pad if left else pad + width
        _leader(pen, (start, y), (u, v), 12, colour, 1, code, scale)
        code_x, label_x = (30, 115) if left else (start + 16, start + 102)
        pen.text((code_x, y), code, fill=colour, font=font(25, True), anchor="lm")
        name = row["label"].replace("FORT-DE-FRANCE", "Fort-de-France")
        pen.text((label_x, y), name, fill=dark, font=font(24), anchor="lm")
    for row in rows:
        key = row["mark"][0]
        x = pad + round(scale * float(row["x_px"]))
        y = top + round(scale * float(row["y_px"]))
        colour = COLOURS[key]
        if key == "V":
            pen.polygon([(x, y - 16), (x + 16, y + 12), (x - 16, y + 12)], fill=colour)
        elif key in "HB":
            if key == "H":
                pen.ellipse((x - 8, y - 8, x + 8, y + 8), fill=colour, outline="white", width=1)
            else:
                pen.rectangle((x - 10, y - 10, x + 10, y + 10), fill=colour, outline="white", width=2)
        else:
            pen.polygon([(x, y - 6), (x + 6, y), (x, y + 6), (x - 6, y)],
                        fill="white", outline=colour, width=2)
    x, y = pad + 110, top + height - 97
    bar = round(scale * 10000 / east.slope)
    pen.line((x, y, x + bar, y), fill=dark, width=7)
    pen.text((x + bar // 2, y - 24), "10 km", anchor="mm", font=font(26), fill=dark)
    pen.text((42, top + height + 28),
             f"Locations from Michaud-Dubuy et al. (2025), Fig. S3    •    doi:{DOI}"
             "    •    WGS 84 / UTM zone 20N, metres", font=font(24), fill=dark)
    pen.text((42, top + height + 77),
             "Modern high-water reference    •    © IGN, BD TOPO® D972, 15 June 2026, Licence Ouverte 2.0"
             "    •    Point labels in cm. No contours or modeled thickness.", font=font(23), fill=muted)
    buf = io.BytesIO()
    base.save(buf, format="PNG")
    return buf.getvalue()


def _marked(raw, rows):
    pad = 275
    base = Image.new("RGB", (2 * pad + WIDTH, HEIGHT), "white")
    base.paste(raw, (pad, 0))
    overlay = ImageDraw.Draw(base, "RGBA")
    for row, left, y in _layout(rows, 1, HEIGHT, 76):
        key = row["mark"]
        u = pad + round(float(row["x_px"]))
        v = round(float(row["y_px"]))
        r = 68 if key[0] in "VFA" else 31
        start = pad if left else pad + WIDTH
        colour = COLOURS[key[0]]
        _leader(overlay, (start, y), (u, v), r, colour + "90", 2, key, 1)
        overlay.ellipse((u - r, v - r, u + r, v + r), outline=colour + "cc", width=3)
        overlay.text((start - 18 if left else start + 18, y), key,
                     fill=colour, font=font(47, True), anchor="rm" if left else "lm")
    return base


def local_cards(rgb, folder):
    """Keep original and overlay private, without source patches in the public repository."""
    if folder.resolve().is_relative_to(ROOT):
        raise ValueError("Keep publisher images outside the checkout")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows = index()
    raw = Image.fromarray(rgb)
    raw.save(folder / "original.png")
    _marked(raw, rows).save(folder / "identified.png")
    markup = ["""<!doctype html><html lang="en"><meta charset="UTF-8">
<title>Pelée 1902 | Original S3 marks</title>
<style>body{font:18px system-ui;margin:3%;color:#1c3540}a{color:#006061}
section{border-top:1px solid #9db4bc;padding:12px 0}img{max-width:100%;height:auto}
.enlarge{image-rendering:pixelated}nav{line-height:1.7}</style>
<h1 id="top">Montagne Pelée, 1902 | S3 inspection</h1>
<p>Local inspection only. The original image remains subject to the publisher's terms.
Follow the supplementary PDF for the legend and surrounding evidence.</p>""",
              f"<p>Michaud-Dubuy et al. (2025), supplementary p. 5, doi:{DOI}. SHA-256 {SHA}.</p>",
              '<p><a href="original.png">Original</a> · <a href="identified.png">Numbered plate</a> '
              '· <a href="calibration.png">Grid and scale</a></p><nav>']
    markup.append(" · ".join(f'<a href="#{r["mark"]}">{r["mark"]}</a>' for r in rows) + "</nav>")
    ticks = Image.new("RGB", (WIDTH, HEIGHT), "white")
    ticks.paste(raw)
    overlay = ImageDraw.Draw(ticks)
    for px, m in registration.axes()[0]:
        overlay.line((px, 0, px, HEIGHT - 1), fill="#ab5632", width=1)
    for px, m in registration.axes()[1]:
        overlay.line((0, px, WIDTH - 1, px), fill="#ab5632", width=1)
    ticks.save(folder / "calibration.png")
    positions = {r["mark"]: r for r in registration.rows()}
    east, north = map(registration.fit, registration.axes())
    _marks, measurements = crosscheck()
    for row in rows:
        key = row["mark"]
        bounds = tuple(row[c] for c in ("left_px", "top_px", "right_exclusive", "bottom_exclusive"))
        crop = raw.crop(bounds)
        crop.save(folder / (key + ".png"))
        item = positions[key]
        e, n = registration.GRID.transform(float(item["lon"]), float(item["lat"]))
        u = round((e - east.intercept) / east.slope - bounds[0])
        v = round((n - north.intercept) / north.slope - bounds[1])
        marked = crop.copy()
        ring = ImageDraw.Draw(marked)
        r = 68 if key[0] in "VFA" else 31
        ring.ellipse((u - r, v - r, u + r, v + r), outline="#ff3333", width=2)
        marked.save(folder / (key + "-back.png"))
        label = html.escape(row["label"])
        info = measurements.get(key, {})
        first = html.escape(info.get("thumbnail_cm") or "—")
        final = html.escape(info.get("native_cm") or "—")
        markup.append(f"""<section id="{key}"><h2>{key} · {label} · {row["role"]}</h2>
<p>{html.escape(row["note"])}. Source centre ({row["x_px"]}, {row["y_px"]}) px,
longitude {item["lon"]}, latitude {item["lat"]}. First and native reads in cm, {first} and {final}.</p>
<p><img src="{key}.png" alt="{key} original"> <img src="{key}-back.png" alt="{key} back projection"></p>
<p>Source pixels, ring from reconverted coordinates, and 2× nearest-neighbour enlargement below.</p>
<img class="enlarge" width="910" height="706" src="{key}.png" alt="Enlarged {key}">
<p><a href="#top">Index</a></p></section>""")
    (folder / "index.html").write_text("\n".join(markup) + "\n</html>\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    ledger = encoded_csv(index())
    if args.verify:
        if INDEX.read_bytes() != ledger:
            raise ValueError("Source crop index changed")
        if sha256(LOCATOR.read_bytes()).hexdigest() != LOCATOR_SHA256:
            raise ValueError("Changed coordinate locator image")
        actual = Image.open(LOCATOR)
        if actual.size != (2399, 2169) or actual.mode != "RGB":
            raise ValueError("Unexpected locator geometry")
        actual.verify()
    else:
        AUDIT.mkdir(parents=True, exist_ok=True)
        INDEX.write_bytes(ledger)
        LOCATOR.write_bytes(locator())
    print("36 source marks indexed")


if __name__ == "__main__":
    main()
