"""Build a portable reading atlas of field symbols, calibrated sections and explicit omissions."""
import argparse
import base64
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from html import escape
from io import BytesIO
import json
from math import hypot
from pathlib import Path
from textwrap import wrap

import numpy as np
from PIL import Image

from benchmarks.andes_chaiten import AUDIT, FOLDER, read_csv, sections, table
from benchmarks.andes_chaiten_registration import GEO_TO_UTM, PANELS
from benchmarks.andes_chaiten_terrain5 import BOX, OFFSET, PIXEL, RADIUS
from benchmarks.sakurajima_satsuma import csv_bytes

VIS = AUDIT / "visual-check"
INK, BLUE, ACCENT, GREY = "#16313c", "#006b78", "#ac391f", "#52696e"
RAW = {p.name: p.file for p in PANELS}
# Bounds x0, y0, x1, y1 in original pixels or PDF points, display scale.
FRAMES = {
    "S1": (0, 0, 896, 503, 2), "S2": (0, 0, 831, 535, 2),
    "P1": (0, 0, 651, 736, 2), "J12": (0, 0, 886, 684, 2),
    "A1": (0, 0, 615, 868, 2),
    "A2": (55, 347, 540, 712, 3), "A3": (55, 347, 540, 712, 3),
    "A4a": (171, 217, 312, 386, 10), "A4b": (305, 65, 470, 213, 10),
    "A4c": (73, 399, 236, 554, 10),
    "A5a": (51, 58, 545, 422, 7), "A5b": (51, 422, 337, 596, 7), "A5c": (337, 422, 545, 596, 9),
}
CREDIT = {
    "S1": "Swanson et al. 2013  ·  Fig. 1  ·  CC BY 4.0",
    "S2": "Swanson et al. 2013  ·  Fig. 2  ·  CC BY 4.0",
    "J12": "Major et al. 2013  ·  Fig. 12  ·  CC BY 4.0",
    "P1": "Pierson et al. 2013  ·  Fig. 1  ·  CC BY",
}
PAGES = {"A1": 4, "A2": 5, "A3": 7, "A4": 10, "A5": 11}
UNIGE = "https://archive-ouverte.unige.ch/unige:30282"
CARDS = 7


def audit(name):
    return read_csv(AUDIT / (name + ".csv"))


def event(row):
    lo, hi = row["value_cm"], row["upper_cm"]
    if row["kind"] == "interval":
        return lo + "–" + hi + " cm"
    if row["kind"] == "measurement":
        return lo + " cm"
    if row["kind"]:
        return row["kind"].replace("_", " ") + " " + lo + " cm"
    return "held"


def inventory():
    ledger = {r["id"]: r for r in audit("localities")}
    by_map = defaultdict(list)
    for r in ledger.values():
        if r["marker"]:
            by_map[r["marker"]].append(r)
    groups = defaultdict(list)
    def add(panel, ident, number, s, station, units, shape, raw, review, evidence, method, label=None, leader=None):
        preferred = list(dict.fromkeys(r["accepted_id"] for r in evidence if r["accepted_id"]))
        selection = " / ".join(k + " " + event(ledger[k]) for k in preferred) or "No fitted event"
        if len(preferred) > 1:
            raise ValueError(f"More than one accepted site assigned to {ident}")
        key = preferred[0] if preferred else ""
        chosen = ledger.get(key, evidence[0])
        use_choice = key and (panel in {"A1", "A2", "A3", "A5c"} or any(r["id"] == key for r in evidence))
        basis = chosen["decision"] if use_choice else evidence[0]["decision"]
        x, y = float(s["x"]), float(s["y"])
        item = dict(id=ident, panel=panel, number=number, x=x, y=y, units=units, station=station, shape=shape,
                    reading=raw or "No linked number", review=review, method=method, fitted=selection,
                    decision=basis, evidence_ids=" ".join(r["id"] for r in evidence), accepted_id=key,
                    label=label, leader=leader)
        groups[panel].append(item)
    fixes = {r["path_index"]: r for r in table("Alfano-1-reread")}
    first = {r["station"]: r for r in table("Alfano-1")}
    totals = {r["station"]: r for r in audit("proximal")}
    for s in audit("figure-sites"):
        panel, number = s["id"].split("-")
        station = s["link"]
        if panel == "A1":
            path = first[station]["path_index"]
            revision = fixes.get(path)
            review = ("First " + revision["first"] + ". " + revision["reason"] if revision
                      else "Station label cross-checked against traverse order and Fig. 5c.")
            r = ledger[s["id"]]
            evidence = [r, ledger[totals[station]["marker"]]]
            raw = "Path " + path + " · location only"
            method = "Station leaders reread after positional comparisons."
        else:
            if panel == "S1" and station in {"FF01+FF02", "TB02", "BR01"}:
                follow = {"FF01+FF02": ["S2-01", "S2-02"], "TB02": ["S2-04"], "BR01": ["S2-09"]}
                evidence = [r for key in follow[station] for r in by_map[key]]
            else:
                evidence = by_map[s["id"]]
            if not evidence:
                raise ValueError("Unreconciled map symbol " + s["id"])
            raw = " / ".join(r["id"] + " " + (r["source_value_cm"] or "—") for r in evidence)
            raw += " cm"
            review = f"First ({s['first_x']}, {s['first_y']}). Centre shift {s['repick_difference_m']} m."
            method = "Pixel self-check against ink, colour and legend."
        add(panel, s["id"], number, s, station, "px", s["shape"], raw, review, evidence, method)
    for s in table("Alfano-4"):
        group = "A4" + s["panel"]
        k = group + "-" + s["path_index"]
        label = (float(s["label_x"]), float(s["label_y"]), s["label_cm"]) if s["label_cm"] else None
        leader = (tuple(float(s[key]) for key in ("x1", "y1", "x2", "y2")) if s["leader"] else None)
        method = ("Fig. 1 path order. Leader " + s["leader"] + "." if label else "Fig. 1 path order. No linked number.")
        add(group, k, s["path_index"], s, s["station"], "pt", ledger[k]["source_class"],
            s["label_cm"] + " cm" if label else "", method, [ledger[k]], "Vector self-check.", label, leader)
    labels = {r["id"]: r for r in table("Alfano-5-labels")}
    leaders = {r["segment"]: r for r in table("Alfano-5-leaders")}
    associations = {r["index"]: r for r in table("Alfano-5-links")}
    counts = Counter(r["label"] for r in associations.values() if r["label"])
    second = {r["mark"]: r for r in read_csv(VIS / "second-reader.csv")}
    for s in audit("alfano-5-sites"):
        key, index = s["id"], s["index"]
        r, source = ledger[key], associations[index]
        t = labels.get(s["label"])
        label = (float(t["x"]), float(t["y"]), t["label_cm"]) if t else None
        t = leaders.get(s["leader"])
        leader = tuple(float(t[a]) for a in ("x1", "y1", "x2", "y2")) if t else None
        first_read = source["first_label"] or "unassigned"
        review = "First " + first_read + "."
        if source["alternative"]:
            review += " Other candidates " + source["alternative"] + "."
        if index in second:
            proposed = second[index]
            if proposed["cm"] != s["label_cm"] or proposed["proposed_id"] != s["linked_station"]:
                raise ValueError(f"Record how competing readings were resolved at {key}")
            review += " Second reader " + (proposed["cm"] + " cm." if proposed["cm"] else "unassigned.")
        if s["leader"]:
            review += " Leader " + s["leader"] + "."
        if counts[s["label"]] > 1:
            review += f" Shared number with {counts[s['label']]} leaders."
        method = "Vector geometry and printed number checked."
        if source["decision"] == "reused":
            method = "Register crosswalk, value-informed. No extra observation."
        elif source["decision"] == "review":
            method = "Crowded association. See competing readings."
        add("A5" + s["panel"], key, index, s, s["linked_station"] or "Unnamed", "pt", s["shape"],
            s["label"] + " · " + s["label_cm"] + " cm" if label else "", review,
            [r], method, label, leader)
    readings = dict(sections())
    for s in table("Alfano-bars"):
        name = s["code"].replace("F9", "F09")
        r = readings[name]
        k = "AL-" + name
        panel = "A" + s["panel"][0]
        review = f"Top {s['top']} pt. Base {s['base']} pt. Stroke {r['stroke_cm']} cm."
        add(panel, k, s["panel"] + "." + s["column"], dict(x=s["x"], y=s["top"]), name, "pt",
            "Scaled log", r["log_cm"] + " cm from 5 cm ruler", review, [ledger[k]],
            "Self-check of vector outline and source column order.")
        groups[panel][-1].update(bar=s)
    return groups


def svg(width, height, parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">\n'
            '<g font-family="DejaVu Sans, sans-serif">\n' + "\n".join(parts) + "\n</g></svg>\n").encode()


def text(x, y, value, size=15, colour=INK, weight=400, anchor="start"):
    return (f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" '
            f'fill="{colour}" text-anchor="{anchor}">{escape(str(value))}</text>')


def line(x, y, u, v, colour, width=1):
    return (f'<line x1="{x:g}" y1="{y:g}" x2="{u:g}" y2="{v:g}" stroke="{colour}" stroke-width="{width}"/>')


def box(x, y, w, h, colour):
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{colour}"/>'


def circle(x, y, radius, fill, stroke="none", width=1):
    return f'<circle cx="{x:g}" cy="{y:g}" r="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>'


def ring(x, y, r):
    return circle(x, y, r, "none", "white", 5) + circle(x, y, r, "none", ACCENT, 2.8)


def pixels(path, x, y, width, height, *, crop=None, attrs=""):
    if crop is not None:
        buffer = BytesIO()
        source_image(path).crop(crop).save(buffer, format="PNG")
        raw, fmt = buffer.getvalue(), "png"
    else:
        raw = path.read_bytes()
        fmt = "jpeg" if path.suffix == ".jpg" else "png"
    encoded = base64.b64encode(raw).decode("ascii")
    return (f'<image x="{x:g}" y="{y:g}" width="{width:g}" height="{height:g}" '
            f'preserveAspectRatio="none" {attrs} xlink:href="data:image/{fmt};base64,{encoded}"/>')


@lru_cache(maxsize=5)
def source_image(path):
    with Image.open(path) as img:
        return img.convert("RGB")


def credits(panel):
    return CREDIT.get(panel, f"Alfano et al. 2011  ·  Fig. {panel[1:]}  ·  Independent drawing from factual coordinates")


def plot(panel, items):
    x0, y0, xmax, ymax, scale = FRAMES[panel]
    w, h = (xmax-x0)*scale, (ymax-y0)*scale
    width, height = w+100, h+155
    parts = [
        box(0, 0, width, height, "#f6f9f9"),
        text(50, 39, f"Chaitén 2008   /   {panel}   /   {len(items)} marks", 24, INK, 700),
        text(50, 68, credits(panel), 18, BLUE),
        f'<g transform="translate(50,92)">', box(0, 0, w, h, "#eff3f1"),
    ]
    if panel in RAW:
        parts.append(pixels(FOLDER/RAW[panel], 0, 0, w, h))
    if panel == "A1":
        parts.append(pixels(FOLDER/"A1-terrain.png", 0, 0, w, h, crop=(22, 22, 637, 890), attrs='opacity=".65"'))
    if panel in {"A5b", "A5c"}:
        left, top, _, _ = BOX[panel[2]]
        img = FOLDER/(panel + "-terrain.png")
        a, b = source_image(img).size
        x, y = ((np.array([left, top])-RADIUS)*PIXEL+OFFSET-[x0, y0])*scale
        parts.append(f'<clipPath id="frame">{box(0, 0, w, h, "white")}</clipPath>')
        parts.append(pixels(img, x, y, a*PIXEL[0]*scale, b*PIXEL[1]*scale,
                            attrs='clip-path="url(#frame)" opacity=".55"'))
    if panel not in RAW:
        every = 100 if panel == "A1" else 25
        for axis, lo, hi in (("x", x0, xmax), ("y", y0, ymax)):
            for v in range((lo // every + 1)*every, hi, every):
                p = (v-lo)*scale
                if axis == "x":
                    parts.extend([line(p, 0, p, h, "#cad7d7"), text(p, -6, v, 12, GREY, anchor="middle")])
                else:
                    parts.extend([line(0, p, w, p, "#cad7d7"), text(-6, p+4, v, 12, GREY, anchor="end")])
    positions = [((r["x"]-x0)*scale, (r["y"]-y0)*scale) for r in items]
    if panel in {"A2", "A3"}:
        for (x, y), r in zip(positions, items, strict=True):
            high = (float(r["bar"]["base"])-r["y"])*scale
            parts += [box(x-15, y, 30, high, "#a4c3c2"),
                      text(x, y+high+22, r["station"], 14, INK, 600, "middle")]
    # Keep numbers clear of all centres and of earlier numbers. A plate is
    # a navigation aid. Its precise linked reading lives on the matching card.
    occupied = set()

    def cells(x, y, a, b):
        return {(i,j) for i in range(int((x-a)//6), int((x+a)//6)+1)
                for j in range(int((y-b)//6), int((y+b)//6)+1)}

    radius = 18 if panel in RAW else 8
    for x, y in positions:
        occupied.update(cells(x, y, radius, radius))
    badges = []
    for r, (x, y) in zip(items, positions, strict=True):
        a = 20 if len(r["number"]) <= 3 else 25
        for d in range(34 if radius < 10 else 48, 410, 12):
            z = [(x+dx*d, y+dy*d) for dx, dy in ((1,-1),(-1,1),(1,1),(-1,-1),(0,-1),(0,1),(-1,0),(1,0))]
            options = [(u,v) for u,v in z if a < u < w-a and 13 < v < h-13]
            selected = next(((u,v) for u,v in options if occupied.isdisjoint(cells(u, v, a, 12))), None)
            if selected:
                u, v = selected
                occupied.update(cells(u, v, a, 12))
                break
        else:
            raise ValueError("No space for " + r["id"])
        length = hypot(u-x, v-y)
        sx, sy = x + (u-x)*radius/length, y + (v-y)*radius/length
        parts.extend((line(sx, sy, u, v, "white", 4), line(sx, sy, u, v, ACCENT, 1.5)))
        badges.extend([ring(x, y, radius), box(u-a, v-12, a*2, 24, INK),
                       text(u, v+5, r["number"], 14, "white", 700, "middle")])
        if panel not in RAW:
            badges.append(circle(x, y, 3, INK))
    if panel in RAW:
        foot = "Rings mark the second pixel picks. See the reading sheets for unmarked views."
    elif panel in {"A1", "A5b", "A5c"}:
        foot = "GLO-30 relief for orientation. Copernicus credit and terms in the source record."
    else:
        foot = "Axes in PDF points, measured from the top left. See the reading sheets for local values."
    for i, col in enumerate("ABCDEFGHIJKL"):
        xpos = w*(i+.5)/12
        parts.extend([text(xpos, h+21, col, 16, BLUE, 700, "middle"),
                      line(w*i/12, h, w*i/12, h+10, BLUE)])
    for j in range(10):
        ypos = h*(j+.5)/10
        parts.extend([text(w+14, ypos+6, j+1, 16, BLUE, 700),
                      line(w, h*j/10, w+10, h*j/10, BLUE)])
    parts.extend([*badges, "</g>", text(50, height-12, foot, 17, GREY)])
    return svg(width, height, parts)


def neighbourhood(row, items):
    """Unmarked and marked pixels if distributable, or a new plot of the geometric facts."""
    panel, ident, x, y = (row[k] for k in ("panel", "id", "x", "y"))
    if panel in RAW:
        src = FOLDER / RAW[panel]
        w, h = source_image(src).size
        l, t = min(w-124, max(0, round(x)-62)), min(h-90, max(0, round(y)-45))
        scale = 2
        centre = ((x-l)*scale+266, (y-t)*scale)
        radius = 19 if panel != "J12" else 15
        return [pixels(src, 0, 0, 248, 180, crop=(l, t, l+124, t+90), attrs=f'id="crop-{ident}"'),
                f'<use xlink:href="#crop-{ident}" x="266"/>', ring(*centre, radius),
                text(124, 202, "Original pixels  ·  2×", 14, GREY, anchor="middle"),
                text(390, 202, "Checked centre", 14, GREY, anchor="middle")]
    if "bar" in row:
        mark = row["bar"]
        scale = 174/302
        q = (float(mark["ruler_base"]) - float(mark["ruler_top"]))*scale
        h = (float(mark["base"])-y)*scale
        return [box(0, 0, 514, 180, "#eff3f1"), box(115, 178-h, 34, h, BLUE),
                line(95, 178, 183, 178, INK, 2), line(95, 178-h, 183, 178-h, ACCENT, 2),
                line(300, 178-q, 300, 178, INK, 2), line(288, 178-q, 312, 178-q, INK, 2),
                line(288, 178, 312, 178, INK, 2),
                text(321, 181-q/2, "5 cm", 16), text(320, 83, f"{q/scale:.3f} pt ruler", 16, BLUE),
                text(320, 58, f"{h/scale:.3f} pt log", 16, BLUE),
                text(257, 202, "Redrawn vertical extents at a common scale", 14, GREY, anchor="middle")]
    scale = 2.35 if panel == "A1" else 5.0
    def pos(a, b):
        return 257+(a-x)*scale, 90+(b-y)*scale
    layers = [f'<clipPath id="clip-{ident}">{box(0, 0, 514, 180, "white")}</clipPath>',
              f'<g clip-path="url(#clip-{ident})">', box(0, 0, 514, 180, "#eff3f1")]
    labels, symbols = [], []
    for other in (sorted(items, key=lambda r: r["id"] == ident)):
        a, b = pos(other["x"], other["y"])
        same = other["id"] == ident
        if not (-190 < a < 704 and -155 < b < 335):
            continue
        colour = ACCENT if same else GREY
        if other["leader"]:
            p, q, r, s = other["leader"]
            layers.append(line(*pos(p, q), *pos(r, s), colour, 2 if same else 1.4))
        if other["label"]:
            p, q, value = other["label"]
            u, v = pos(p, q)
            if -70 < u < 515 and 0 < v < 205:
                labels.append(text(u, v, value, 21, colour, 700 if same else 400))
        if not (-10 < a < 524 and -10 < b < 190):
            continue
        if panel == "A1":
            labels.append(text(a+7, b-5, other["station"], 14, colour, 700 if same else 400))
        if other["shape"] == "diamond":
            symbols.append(f'<path d="M{a:g},{b-6:g} l6,6 -6,6 -6,-6 z" fill="{colour}"/>')
        else:
            symbols.append(circle(a, b, 5, colour))
    caption = "Station tags redrawn beside symbol centres" if panel == "A1" else "Number origins and leader coordinates redrawn in PDF space"
    return layers + labels + symbols + [ring(257, 90, 9), "</g>", text(257, 202, caption, 14, GREY, anchor="middle")]


def card_sheet(panel, items, start):
    w, dy = 1240, 237
    group = items[start:start+CARDS]
    height = 140 + dy * len(group)
    parts = [
        box(0, 0, w, height, "#eef4f4"),
        text(28, 39, f"Chaitén 2008   /   {panel}   /   Marks {start+1}–{start+len(group)} of {len(items)}", 24, INK, 700),
        text(28, 70, credits(panel), 18, BLUE),
        text(w-28, 38, "2026-12-14 UTC", 15, GREY, 400, "end"),
    ]
    for i, row in enumerate(group):
        x, y = row["x"], row["y"]
        pos = f"({x:g}, {y:g}) {row['units']}"
        title = f"{row['id']}   /   {row['station']}   /   {row['shape']}"
        parts.extend([f'<g id="mark-{row["id"]}" transform="translate(18,{91+i*dy})">',
                      box(0, 0, w-36, dy-8, "white"), '<g transform="translate(12,12)">',
                      *neighbourhood(row, items), "</g>",
                      text(550, 31, title, 19, INK, 700), text(1186, 31, pos, 15, GREY, 400, "end"),
                      text(550, 83, row["fitted"], 18, BLUE, 700)])
        content = row["reading"]
        parts.append(text(550, 57, content, 16 if len(content) < 65 else 14, ACCENT, 600))
        y0 = 110
        for paragraph, tone in ((row["decision"], INK), (row["review"] + " " + row["method"], GREY)):
            for chunk in wrap(paragraph, width=72):
                parts.append(text(550, y0, chunk, 15, tone))
                y0 += 20
            y0 += 6
        if y0 > 242:
            raise ValueError("Card text overflow at " + row["id"])
        parts.append("</g>")
    foot = ("Only the highlighted copy is annotated. Dashes retain source omissions."
            if panel in RAW else "Independent factual diagrams. Consult the original for unaltered vector evidence and artwork.")
    parts.append(text(28, height-19, foot, 16, GREY))
    return svg(w, height, parts)


def panel_link(panel):
    if panel in RAW:
        return f"[Original plate](../../../sources/chaiten-2008/{RAW[panel]})"
    return f"[Original article, PDF p. {PAGES[panel[:2]]}]({UNIGE})"


def worked():
    """Check every map transform independently of the source-calibration routines."""
    examples = {"S1": "S1-04", "S2": "S2-09", "P1": "P1-01", "J12": "J12-03", "A1": "A1-01",
                "A5a": "A5a-020", "A5b": "A5b-278", "A5c": "A5c-397"}
    regs = json.loads((AUDIT / "registration.json").read_text())
    regs.update({"A5"+k: v for k, v in json.loads((AUDIT / "alfano-5-registration.json").read_text()).items()})
    results = []
    for row in audit("figure-sites") + audit("alfano-5-sites"):
        ident = row["id"]
        panel = ident.split("-")[0]
        matrix = np.asarray(regs[panel]["coefficients"])
        pos = np.array([float(row["x"]), float(row["y"])])
        direct = panel.startswith("A5")
        lon, lat = float(row["longitude"]), float(row["latitude"])
        from_geo = [lon, lat] if direct else GEO_TO_UTM.transform(lon, lat)
        u, v = pos @ matrix[:2, :] + matrix[2, :]
        x, y = (from_geo - matrix[2, :]) @ np.linalg.inv(matrix[:2, :])
        err = hypot(*(np.array([x, y]) - pos))
        if err > .005:
            raise ValueError(f"Unexpected map roundtrip at {ident}")
        if ident == examples[panel]:
            results.append(dict(id=ident, x=row["x"], y=row["y"], units="pt" if direct else "px",
                                ax=matrix[0, 0], bx=matrix[1, 0], cx=matrix[2, 0],
                                ay=matrix[0, 1], by=matrix[1, 1], cy=matrix[2, 1],
                                crs="WGS84" if direct else "UTM 18S",
                                u=f"{u:.9f}", v=f"{v:.9f}", longitude=row["longitude"], latitude=row["latitude"],
                                inverse_x=f"{x:.8f}", inverse_y=f"{y:.8f}", return_error=f"{err:.8f}"))
    if len(results) != len(examples):
        raise ValueError("Missing worked registration")
    return results


def grid_position(row):
    panel = row["panel"]
    x0, y0, xmax, ymax, _ = FRAMES[panel]
    col = int(12 * (row["x"]-x0) / (xmax-x0))
    line_no = int(10 * (row["y"]-y0) / (ymax-y0))
    if not (0 <= col < 12 and 0 <= line_no < 10):
        raise ValueError("Out of frame " + row["id"])
    return "ABCDEFGHIJKL"[col] + str(line_no+1)


def files():
    groups = inventory()
    records = []
    keys = set()
    for panel in FRAMES:
        items = groups[panel]
        yield "plates/"+panel+".svg", plot(panel, items)
        headers = [f"# {credits(panel)}", "", f"{panel_link(panel)} · [Numbered marks](plates/{panel}.svg) · "
                   "[Reading record](review.csv) · [Ledger](../localities.csv)", "",
                   "Columns A–L and rows 1–10 divide the numbered frame equally, from top left. "
                   "The first link in each row opens its numbered reading card. "
                   "An accepted ID can refer to another source for the same site.", "",
                   "| Mark | Grid | Number | Card | Station | Reading | Linked observation |",
                   "|---|---|---|---|---|---|---|"]
        for i, r in enumerate(items):
            if r["id"] in keys:
                raise ValueError("Duplicate mark " + r["id"])
            keys.add(r["id"])
            number, ix = divmod(i, CARDS)
            path = f"cards/{panel}-{number+1:02d}.svg"
            if ix == 0:
                yield path, card_sheet(panel, items, i)
            grid = grid_position(r)
            headers.append(f"| [{r['id']}]({path}) | {grid} | {r['number']} | {ix+1} | "
                           f"{r['station']} | {r['reading']} | {r['fitted']} |")
            record = {k: v for k, v in r.items() if k not in {"label", "leader", "bar"}}
            record.update(grid=grid, sheet=path, card=ix+1, checked_utc="2026-12-14")
            records.append(record)
        yield panel+".md", ("\n".join(headers)+"\n").encode()
    if len(records) != 556 or set(groups) != set(FRAMES):
        raise ValueError("Unexpected Chaitén visual review inventory")
    yield "review.csv", csv_bytes(list(records[0]), records)
    rows = worked()
    yield "worked.csv", csv_bytes(list(rows[0]), rows)


def run(verify=False):
    hashes = []
    def emit(name, content):
        path = VIS / name
        if verify:
            if content != path.read_bytes():
                raise ValueError("Different Chaitén visual check " + name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    for name, content in files():
        hashes.append(f"{sha256(content).hexdigest()}  {name}")
        emit(name, content)
    emit("SHA256SUMS", ("\n".join(hashes)+"\n").encode())
    print(f"Replayed {len(hashes)} Chaitén review files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
