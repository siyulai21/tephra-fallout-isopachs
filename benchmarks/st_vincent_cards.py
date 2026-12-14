"""Number and enlarge the original St Vincent station marks and section readings.

The source edition is shared by U1 and U2. Every enlargement points to the
untouched source pixel lattice. Annotation geometry has no geographic role.
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from html import escape
import io
import json
from math import ceil, floor, hypot

from PIL import Image

from benchmarks.st_vincent_evidence import audit, positions
from benchmarks.st_vincent_panels import ORIGINALS, read, survey
from benchmarks.st_vincent_sources import AUDIT, SRC, csv_rows

OUT = AUDIT / "figures"
INK, ACCENT, HOT = "#113747", "#007575", "#9b2740"
META = {
    "C2": ("Cole et al.  ·  Figure 2", "10.1144/SP539-2022-292"),
    "C10": ("Cole et al.  ·  Figure 10", "10.1144/SP539-2022-292"),
    "F1": ("Constantinescu et al.  ·  Figure 1", "10.1144/SP539-2023-38"),
    "S2": ("Constantinescu et al.  ·  Figure S2", "10.6084/m9.figshare.23507363.v1"),
}
SHEETS = {
    "F1": ("F1", "Station and grain-sample locators"),
    "C2": ("C2", "Profile and station locators"),
    "C10a": ("C10", "a   /   U1"),
    "C10b": ("C10", "b   /   U2"),
    "C10c": ("C10", "c   /   U3"),
    "C10d": ("C10", "d   /   U4–7"),
    "C10e": ("C10", "e   /   Total"),
    "S21": ("S2", "Upper plot   /   U1"),
    "S22": ("S2", "Lower plot   /   U2"),
}
COLS = 4
CW, CH = 352, 290
ZOOM, CROP = 5, (64, 34)


def printed73():
    """Show the test position separately from actual marks on both locators."""
    registration = json.loads((AUDIT / "registration.json").read_text())
    raw = survey()
    ll = positions(raw)[72]
    en = [float(raw[72][k]) for k in ("E_m", "N_m")]
    c2 = registration["C2"]
    de, dn = (x - o for x, o in zip(en, c2["origin_m"], strict=True))
    a, b = (registration["F1"][axis]["coefficients"] for axis in ("longitude", "latitude"))
    f1_xy = [(ll[0] - a[1]) / a[0], (ll[1] - b[1]) / b[0]]
    c2_xy = [u * de + v * dn + c for u, v, c in c2["matrix"]]
    for sheet, (x, y) in (("F1", f1_xy), ("C2", c2_xy)):
        yield dict(mark=f"{sheet}-P73", x=f"{x:.2f}", y=f"{y:.2f}", possible_S1="73",
                   symbol="projected", qualification="Printed position. No matching locator dot.")


def sheets():
    groups = {key: [] for key in SHEETS}
    colours = [dict(r, possible_S1=r["S1_row"]) for r in audit("colour-check.csv")]
    for row in read("locator-marks.csv") + list(printed73()) + read("cole-figure10.csv") + colours:
        key = row["mark"].split("-", 1)[0]
        group = groups[key]
        i = len(group)
        group.append(dict(row, tag=f"{chr(65 + i % COLS)}{1 + i // COLS}", sheet=key))
    return groups


def shape_text(x, y, value, size=14, *, color=INK, bold=False, anchor="start"):
    return (f'<text x="{x:g}" y="{y:g}" font-size="{size:g}" fill="{color}" text-anchor="{anchor}"'
            f' font-weight="{"bold" if bold else "normal"}">{escape(str(value))}</text>')


def svg(plate, width, height, title, crops="", *, original=True):
    if original:
        path = SRC / ORIGINALS[plate]
        with Image.open(path) as img:
            w, h = img.size
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        mime = "png" if path.suffix == ".png" else "jpeg"
        crops += f'<image id="plate" width="{w}" height="{h}" xlink:href="data:image/{mime};base64,{data}"/>'
    return ['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            'font-family="DejaVu Sans,sans-serif">',
            f'<title>{escape(title)}</title>',
            '<rect width="100%" height="100%" fill="#edf2f4"/>',
            '<defs>', crops, '</defs>']


def credit(plate, y):
    title, doi = META[plate]
    return [shape_text(24, y, f"© 2023 The Authors   /   {title}   /   doi.org/{doi}   /   CC BY 4.0", 14, bold=True),
            shape_text(24, y + 22, "Annotations and crops added for field review. Source licence at "
                       "creativecommons.org/licenses/by/4.0/. No endorsement implied.", 13)]


def finish(out):
    return ("\n".join(out + ["</svg>"]) + "\n").encode()


def clip(ident, w, h):
    return f'<clipPath id="{ident}"><rect width="{w}" height="{h}"/></clipPath>'


def target(row):
    return float(row["x"]) + .5, float(row["y"]) + .5


def crop_image(image, sx, sy):
    """Lossless crops keep readers from decoding a full plate at every mark."""
    w, h = CROP
    if not (0 <= sx <= image.width - w and 0 <= sy <= image.height - h):
        raise ValueError("Card would be clipped")
    buf = io.BytesIO()
    image.crop((sx, sy, sx+w, sy+h)).save(buf, format="PNG")
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return (f'<image transform="scale({ZOOM})" width="{w}" height="{h}" '
            f'xlink:href="data:image/png;base64,{data}" image-rendering="optimizeSpeed"/>')


def line_label(row, ledger):
    key, mark, possible = row["sheet"], row["mark"], row["possible_S1"]
    single = bool(possible and "+" not in possible)
    num = int(possible) if single else None
    name = f"S1 {num}" if single else "group" if possible else "unassigned"
    loc = f"{row['x']}, {row['y']} px"
    if key in ("F1", "C2"):
        if row["symbol"] == "projected":
            return name, f"{loc}   ·   projected", "Printed position lacks a matching dot", "Disputed position   /   omit both"
        value = f"Printed number {row['place_label']}" if row["place_label"] else {
            "yellow": "Station locator", "orange": "Thickness locator", "green": "Section locator",
            "red": "Grain sample"}[row["symbol"]]
        outcome = "Position check only"
        if num == 73:
            outcome = "Possible S1 73 alternative   /   omit"
        elif num and ledger["U1"][num]["accepted_id"] and not ledger["U1"][num]["kind"]:
            primary = int(ledger["U1"][num]["accepted_id"][-2:])
            outcome = f"Possible repeat   /   link to S1 {primary}"
        elif not single:
            outcome = "Unresolved tie   /   no added site"
        return name, f"{loc}   ·   {row['symbol']}", value, outcome
    if key.startswith("S2"):
        unit = row["unit"]
        where = f"{loc}   ·   {row['status']}"
        bar = row["closest_bar_cm"]
        reading = f"RGB {row['RGB']}   /   " + (f"bar ≈ {bar} cm" if bar else "no bar match")
    else:
        unit = {"C10a": "U1", "C10b": "U2"}.get(key)
        where = f"{loc}   ·   {row['pick']}"
        reading = f"{row['initial_mm']} → {row['reread_mm']} mm   ·   {row['status']}"
    if not unit:
        outcome = "Later unit   /   no early depth" if key != "C10e" else "Whole deposit   /   no early split"
    elif not single:
        outcome = "Unresolved tie   /   no added site"
    else:
        r = ledger[unit][num]
        case = f"S1 {r['source_value_cm']} cm"
        if r["kind"]:
            outcome = f"{case}   /   use {r['value_cm']} cm"
        elif r["accepted_id"]:
            outcome = f"{case}   /   link to S1 {int(r['accepted_id'][-2:])}"
        elif num == 73:
            outcome = f"{case}   /   position disputed"
        else:
            outcome = "S1 zero   /   unresolved"
    return name, where, reading, outcome


def panel(key, group, ledger):
    plate, heading = SHEETS[key]
    title = "St Vincent     /     " + META[plate][0] + "     /     " + heading
    width = CW * COLS + 32
    bottom = 126 + CH * ceil(len(group) / COLS)
    w, h = CROP
    out = svg(plate, width, bottom + 78, title, original=False)
    with Image.open(SRC / ORIGINALS[plate]) as im:
        original = im.convert("RGB")
    guide = ("First → second reading in millimetres. Slashes join unresolved labels. A question mark flags doubt."
             if plate == "C10" else
             "The closest bar colour gives a visual cross-check. Touching patches need not represent the target dot."
             if plate == "S2" else
             "A station tie is a candidate. Numbered sections and Table S1 use different identifiers.")
    out += [shape_text(24, 41, title, 24, bold=True),
            shape_text(24, 71, guide, 16),
            shape_text(24, 96, "Original pixels at 5×. Edge ticks point to the pick. "
                       "Card codes use column A–D and row from the top.", 16)]
    for i, row in enumerate(group):
        x, y = 16 + CW * (i % COLS), 117 + CH * (i // COLS)
        tx, ty = target(row)
        sx, sy = floor(tx - w / 2), floor(ty - h / 2)
        dx, dy = ZOOM * (tx - sx), ZOOM * (ty - sy)
        name, where, reading, outcome = line_label(row, ledger)
        title = f"{row['mark']}   /   {name}"
        out += [f'<g id="{row["mark"]}" transform="translate({x} {y})">',
                f'<title>{escape(row["mark"] + " · " + row.get("qualification", ""))}</title>',
                f'<rect x="4" y="0" width="{CW - 8}" height="{CH - 9}" fill="white"/>',
                shape_text(16, 23, title, 15, bold=True),
                shape_text(CW - 16, 23, row["tag"], 15, color=ACCENT, bold=True, anchor="end"),
                shape_text(16, 43, where, 13),
                '<g transform="translate(16 55)">',
                crop_image(original, sx, sy),
                f'<path d="M{dx:g} -1 v-8 M{dx:g} {ZOOM*h+1} v8 M-1 {dy:g} h-8 M{ZOOM*w+1} {dy:g} h8"'
                f' stroke="{HOT}" stroke-width="2.4" fill="none"/>',
                '</g>',
                shape_text(16, 248, reading, 12 if len(reading) > 38 else 14, bold=True),
                shape_text(16, 269, outcome, 13, color=HOT if row["mark"] == "C10a-S28" else ACCENT),
                '</g>']
    return finish(out + credit(plate, bottom + 17))


def label_choices(group, factor, printed):
    """Lay out short labels without covering picked centres or other labels."""
    xy = [target(row) for row in group]
    pointers = {}
    # Place the most crowded labels first, independent of raster decoding.
    nearest = sorted(range(len(group)), key=lambda i: -sum(
        hypot(px - xy[i][0], py - xy[i][1]) < 28 * factor for px, py in xy))
    options = sorted(((u, v) for u in range(-7, 8) for v in range(-10, 11)
                      if abs(u) + abs(v) > 1),
                     key=lambda p: (hypot(p[0] * 7, p[1] * 5), abs(p[1]), p))
    for i in nearest:
        x, y = xy[i]
        best, score = None, float("inf")
        for u, v in options:
            dx, dy = u * 7 * factor, v * 5 * factor
            distance = hypot(dx, dy)
            if distance >= score:
                break
            ax, ay = x + dx, y + dy
            if min(ax, ay) < 8 * factor:
                continue
            if any(abs(ax - px) < 10 * factor and abs(ay - py) < 8 * factor for px, py in xy):
                continue
            if any(abs(ax - a) < 14 * factor and abs(ay - b) < 8 * factor for a, b in pointers.values()):
                continue
            # Prefer a clear line. In a touching cluster that may be impossible.
            penalty = 0.
            if printed:
                # Prefer unprinted background to numbers and contours.
                extent = floor(ax - 7*factor), floor(ay - 4*factor), ceil(ax + 7*factor), ceil(ay + 4*factor)
                penalty += .46 * printed.crop(extent).histogram()[255]
            for px, py in xy:
                along = ((px - x) * dx + (py - y) * dy) / distance
                if 3 * factor < along < distance and abs((px - x) * dy - (py - y) * dx) < distance * 3 * factor:
                    penalty += 7 * factor
            if distance + penalty < score:
                best, score = (ax, ay), distance + penalty
        if best is None:
            raise ValueError(f"Unable to place tag for {group[i]['mark']}")
        pointers[i] = best
    return [pointers[i] for i in range(len(group))]


def overview(plate, groups, section_rows):
    with Image.open(SRC / ORIGINALS[plate]) as im:
        width, height = im.size
        printed = im.convert("L").point(lambda v: 255 if v < 132 else 0) if plate == "C10" else None
    scale = 2
    product_width = width * scale + 48
    bottom = 135 + height * scale
    title = "St Vincent     /     " + META[plate][0] + "     /     Card locations"
    guide = {
        "C2": "Yellow station locators. R1–R9 point to the bases of nine drawn sections. "
              "Dashed red ring at the projected Table S1 position 73.",
        "F1": "Thickness, grain sample and section locators. Dashed red ring at "
              "the projected Table S1 position 73.",
        "C10": "Separate sets of tags in a–e. Panel f supplies contours only. "
               "Orange rings identify the inland point compared with Table S1 28.",
        "S2": "Table S1 positions on the U1 and U2 plots, including zero and ambiguous sites. "
              "A ring need not correspond to a coloured patch.",
    }[plate]
    out = svg(plate, product_width, bottom + 84, title)
    out += [shape_text(24, 44, title, 28, bold=True),
            shape_text(24, 78, guide, 19),
            shape_text(24, 107, "Use panel, column letter and row number to find each unmarked enlargement. "
                       "Zoom in to read the tags. All annotations are additions.", 18),
            f'<g transform="translate(24 130) scale({scale})">',
            '<use xlink:href="#plate"/>']
    marks, tags = [], []
    for sheet, group in groups.items():
        if SHEETS[sheet][0] != plate:
            continue
        points = group.copy()
        if plate == "C2":
            points += [dict(mark=r["section"], x=r["section_x"], y=r["base"], tag=f"R{i+1}")
                       for i, r in enumerate(section_rows)]
        factor = {"F1": 1.33, "C2": 1., "S2": 1.45, "C10": .94}[plate]
        for row, (ax, ay) in zip(points, label_choices(points, factor, printed), strict=True):
            x, y = target(row)
            r = 3.15 * factor
            tx, ty = x + (ax - x) * r / hypot(ax - x, ay - y), y + (ay - y) * r / hypot(ax - x, ay - y)
            label = row["tag"]
            if not (ax + 7 * factor < width and ay + 4 * factor < height):
                raise ValueError(row["mark"])
            dashed = row.get("symbol") == "projected"
            hot = dashed or (plate == "C10" and row["mark"].endswith("-S28"))
            stroke = "#dc470a" if hot else "#065d70"
            dash = ' stroke-dasharray="2 1"' if dashed else ""
            marks.append(f'<g><title>{row["mark"]}</title>')
            for color, weight in (("#ffffff", 1.36), (stroke, .67)):
                style = f'fill="none" stroke="{color}" stroke-width="{weight*factor:g}"'
                marks.append(f'<path d="M{tx:.2f},{ty:.2f} L{ax:.2f},{ay:.2f}" {style}/>')
                marks.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r:g}" {style}{dash}/>')
            marks.append("</g>")
            tags += [f'<g transform="translate({ax:.2f} {ay:.2f}) scale({factor})">',
                     f'<rect x="-6.4" y="-3.4" width="12.8" height="6.8" fill="{stroke}" '
                     'stroke="white" stroke-width=".45" rx=".9"/>',
                     shape_text(0, 1.8, label, 5, color="white", anchor="middle", bold=True), '</g>']
    return finish(out + marks + tags + ["</g>"] + credit(plate, bottom + 28))


def columns(section_rows):
    """Profile picks at common native scale, with contact ticks outside each crop."""
    comparisons = {r["section"]: r for r in audit("section-comparison.csv")}
    title = "St Vincent     /     Cole et al.  ·  Figure 2     /     Nine drawn sections"
    width = 1432
    # Each band targets a different manuscript height.
    heights = (300, 720, 760)
    scales = (2., 1.65, 1.65)
    bottom = 130 + sum(ceil(h * s) + 188 for h, s in zip(heights, scales, strict=True))
    crops = "".join(clip(f"section{i}", 208, h) for i, h in enumerate(heights))
    out = svg("C2", width, bottom + 84, title, crops)
    out += [shape_text(24, 40, title, 26, bold=True),
            shape_text(24, 72, "Left ticks mark chosen lower contacts, U1 and U2 in red and teal. "
                       "Right ticks mark their upper contacts.", 16),
            shape_text(24, 95, "Black and grey at right give two possible tops. "
                       "Scale differs by source panel. Drawn heights are diagnostic only.", 16)]
    rtop = 126
    for i, row in enumerate(section_rows):
        c = comparisons[row["section"]]
        band = i // 3
        height, scale = heights[band], scales[band]
        x = 20 + 464 * (i % 3)
        sx = int(float(row["section_x"])) - 58
        sy = ceil(float(row["base"])) + 18 - height
        if sy < 0 or sy > float(row["outer_top"]):
            raise ValueError("Section would be clipped")
        label = f"R{i+1}     {row['section']}     /     {row['location']}"
        out += [f'<g transform="translate({x} {rtop})">',
                f'<rect width="456" height="{ceil(height*scale)+177}" fill="white"/>',
                shape_text(18, 28, label, 16, bold=True),
                shape_text(18, 53, f"Axis at {row['section_x']}, {row['base']} px   /   "
                           f"{c['mm_per_px']} mm per native pixel", 14),
                f'<g transform="translate({(456 - 208*scale)/2:g} 68) scale({scale})">',
                f'<g clip-path="url(#section{band})">',
                f'<use x="{-sx}" y="{-sy}" xlink:href="#plate"/></g>']
        for key, left, color in (("base", True, HOT), ("U2_base", True, ACCENT),
                                 ("U1_top", False, HOT), ("U2_top", False, ACCENT),
                                 ("outer_top", False, "#8f989d"), ("top", False, "#141516")):
            if not row[key] or (key == "base" and not row["U1_top"]):
                continue
            y = float(row[key]) + .5 - sy
            line = "M-9" if left else "M209"
            out.append(f'<path d="{line} {y:g} h8" stroke="{color}" stroke-width="1.5"/>')
        y = 98 + ceil(height * scale)
        out += ['</g>',
                shape_text(18, y, f"U1   {c['U1_drawn_mm'] or '—'} mm    /    U2   {c['U2_drawn_mm']} mm",
                           15, bold=True),
                shape_text(18, y + 25, f"Top   {c['top_mm']} mm    /    outer edge   {c['outer_top_mm']} mm", 15),
                shape_text(18, y + 51, f"Candidate S1 {row['possible_S1']}   /   no additional depth", 14, color=ACCENT),
                '</g>']
        if i % 3 == 2:
            rtop += ceil(height * scale) + 188
    return finish(out + credit("C2", bottom + 20))


def index(groups, sections):
    lines = [
        "# St Vincent field plates and reading sheets", "",
        "Each panel has its own card codes. **B3** means column B, third row from the top. "
        "Use the numbered map to locate the card, or look up a Table S1 row below. "
        "Zoom or open an SVG in a separate tab for full resolution.", "",
        "[Reading rules, disputes and calibration](../MAPS.md) · "
        "[Complete register including untied marks](index.csv) · "
        "[Sources and licences](../../../sources/soufriere-st-vincent-2021/README.md)", "",
        "| Plate | Original and key | Numbered overview | Reading sheets |",
        "|---|---|---|---|"]
    for plate in ("F1", "C2", "C10", "S2"):
        cards = [f"[{label}]({key}.svg)" for key, (source, label) in SHEETS.items() if source == plate]
        if plate == "C2":
            cards += ["[Drawn sections](profiles.svg)"]
        title = META[plate][0].replace("  ·  ", " ")
        lines.append(f"| {title} | [Native image](../../../sources/soufriere-st-vincent-2021/"
                     f"{ORIGINALS[plate]}) | [{plate}]({plate}-map.svg) | {' · '.join(cards)} |")
    lines += ["", "## Table S1 crosswalk", "",
              "Each link points to the sheet containing the named card. Repeated links indicate "
              "competing readings or unresolved groups. P73 in F1 and C2 is a position test. "
              "The lower and upper rows in Figure S2 include colour checks at printed zeros. "
              "A dash means no proposed tie. Rows 78 and 79 in Barbados lie outside the station plots.",
              "", "| S1 | F1 | C2 | a | b | c | d | e | S2 U1 | S2 U2 | Profile |",
              "|---|" + "---|" * (len(groups) + 1)]
    links = defaultdict(list)
    register = []
    for key, rows in groups.items():
        for r in rows:
            register.append(dict(mark=r["mark"], locator=r["tag"], sheet=f"{key}.svg",
                                 possible_S1=r["possible_S1"], x=r["x"], y=r["y"]))
            for num in r["possible_S1"].split("+"):
                if num:
                    links[num, key].append(f"[{r['tag']}]({key}.svg)")
    for i, row in enumerate(sections, 1):
        nums = list(filter(None, (row["possible_S1"], row["other_S1"])))
        register.append(dict(mark=row["section"], locator=f"R{i}", sheet="profiles.svg",
                             possible_S1="+".join(nums), x=row["section_x"], y=row["base"]))
        for num in nums:
            links[num, "profiles"].append(f"[R{i}](profiles.svg)")
    for num in map(str, range(1, 80)):
        cells = [" ".join(links[num, key]) or "—" for key in (*groups, "profiles")]
        lines.append(f"| {num} | " + " | ".join(cells) + " |")
    lines += ["", "## Marks without a secure S1 number", "",
              "The complete register also includes tentative and grouped ties. "
              "The table here lists the marks with an empty proposed S1 field.", "",
              "| Mark | Locator | First and second reading, if applicable | Comment |", "|---|---|---|---|"]
    for key, rows in groups.items():
        for r in rows:
            if r["possible_S1"]:
                continue
            values = f"{r['initial_mm']} → {r['reread_mm']} mm" if "initial_mm" in r else "—"
            lines.append(f"| {r['mark']} | [{r['tag']}]({key}.svg) | {values} | {r['qualification']} |")
    lines += ["", "## Credits", "",
              "Original figures © 2023 the authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
              "Station cards, section comparisons, overlays and crosswalk added here. "
              "See the [source register](../../../sources/soufriere-st-vincent-2021/README.md) "
              "for full credits, scope and terms.", ""]
    return {"README.md": "\n".join(lines).encode(), "index.csv": csv_rows(register)}


def assets():
    groups = sheets()
    sections = read("cole-sections.csv")
    ledger = {u: {i: r for i, r in enumerate(audit(f"{u.lower()}/localities.csv")[:79], 1)}
              for u in ("U1", "U2")}
    if sum(map(len, groups.values())) != 595:
        raise ValueError("Review missing or additional marks")
    for key, group in groups.items():
        yield f"{key}.svg", panel(key, group, ledger)
    for plate in ORIGINALS:
        yield f"{plate}-map.svg", overview(plate, groups, sections)
    yield "profiles.svg", columns(sections)
    yield from index(groups, sections).items()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true", help="Write the annotated plates and sheets")
    args = p.parse_args()
    if args.write:
        OUT.mkdir(exist_ok=True)
    for name, payload in assets():
        dest = OUT / name
        if args.write:
            dest.write_bytes(payload)
        if dest.read_bytes() != payload:
            raise ValueError(f"Regenerate {dest}")
        print(name, len(payload), flush=True)


if __name__ == "__main__":
    main()
