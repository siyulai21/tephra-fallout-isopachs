"""Generate numbered USGS plates and lossless contact sheets for May 18, 1980.

All crops use the native scan array. Marks and contact indicators go on a
separate overview or outside the unaltered evidence pixels on a reading card.
"""
from functools import lru_cache
from hashlib import sha256
import math
from pathlib import Path

from matplotlib import get_data_path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from benchmarks.european_airfall import read_csv
from benchmarks.helens_reinspection_layers import CHANNELS, PLATES
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks.source_fixtures import plate_links

# Native source crop (left, top, right, bottom), exclusive right and bottom.
# The numbered maps are enlarged twice. The numbered columns remain at 1:1.
PANELS = {
    244: ((305, 55, 3110, 2250), 2, "Moore and Sisson", "Measurement points and numbered sections"),
    261: ((95, 207, 2450, 2025), 2, "Waitt", "Blast deposits and associated fallout"),
    355: ((103, 1360, 2595, 3140), 2, "Waitt and Dzurisin", "Blast deposits and total fallout"),
    247: ((103, 2720, 3250, 4130), 1, "Moore and Sisson", "Fallout above the surge deposits"),
    259: ((68, 200, 3290, 4050), 1, "Waitt", "A3 caps along profiles A–D"),
    359: ((62, 230, 3315, 2520), 1, "Waitt and Dzurisin", "Fallout along profiles A–C"),
}
STEP = 320  # grid spacing in source pixels
PAPER, WHITE = "#F2F5F6", "#FFFFFF"
NAVY, SLATE, LINE = "#10293D", "#465F70", "#C7D6DD"
ACCEPT, HOLD, DOT = "#006454", "#993D18", "#254F92"
COLOR = {"read": ACCEPT, "held": HOLD, "unlinked": DOT}
STATUS = {"component": "Airborne minimum", "graphical": "Graphical bracket",
          "paper_minimum": "Dry field minimum", "position": "Position uncertain",
          "overlap": "Possible overlap", "unresolved": "Unresolved cap"}


@lru_cache(maxsize=None)
def font(size, bold=False):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / face), size)


def label(draw, x, y, text, size=20, ink=NAVY, bold=False, anchor="lt"):
    draw.text((x, y), text, font=font(size, bold), fill=ink, anchor=anchor)


def paragraph(draw, x, y, width, text, size, lines):
    """Wrap by type advance and reject a clipped decision."""
    line, count = "", 0
    for word in text.split() + [""]:
        candidate = (line + " " + word).strip()
        if not word or draw.textlength(candidate, font=font(size)) > width:
            if not line or count >= lines:
                raise ValueError(f"Decision did not fit its card: {text}")
            label(draw, x, y + count * (size + 6), line, size, SLATE)
            line, count = word, count + 1
        else:
            line = candidate


def page_header(draw, width, title, subtitle, page):
    draw.rectangle((0, 0, width, 117), fill=NAVY)
    label(draw, 28, 24, title, 36, WHITE, True)
    label(draw, 30, 77, subtitle, 21, "#D4E7EF")
    label(draw, width-30, 33, page, 23, WHITE, True, "rt")


def figure_entries(panel, marks, sections):
    mapping = {r["section"]: r for r in sections}
    on_map = panel in (244, 261, 355)
    box, zoom = PANELS[panel][:2]
    left, top, right, bottom = box
    for row in marks if on_map else sections:
        if int(row["map" if on_map else "figure"]) != panel:
            continue
        x = round(float(row["x_px"]))
        y = round(float(row["y_px" if on_map else "card_y_px"]))
        if not left < x < right or not top < y < bottom:
            raise ValueError(f"Coordinate outside numbered crop: {row}")
        key = row["mark" if on_map else "section"]
        links = row["associated_columns"].split() if on_map else [key]
        state = ("read" if any(mapping[k]["accepted_id"] for k in links)
                 else "held" if links else "unlinked")
        tile = chr(65 + (x-left)//STEP) + str(1 + (y-top)//STEP)
        yield dict(id=key, number=key.split("-")[1], panel=panel, grid=tile, x=x, y=y,
                   state=state, scale=zoom, left=left, top=top, right=right, bottom=bottom)


def layout(plate, centers, radius, limits):
    """Reserve all symbol disks first. Place IDs in the most crowded areas first."""
    left, top, right, bottom = limits
    mask = Image.new("L", plate.size)
    labels = ImageDraw.Draw(mask)
    gray = plate.convert("L")
    points = np.array(list(centers.values()))
    crowded = np.sum(np.linalg.norm(points[:, None] - points[None, :], axis=2) < 225, axis=0)
    for x, y in centers.values():
        r = radius + 4
        labels.ellipse((x-r, y-r, x+r, y+r), fill=255)
    angles = [180, 0, 90, 270, 135, 45, 225, 315, 150, 30, 210, 330,
              105, 75, 255, 285, 165, 15, 195, 345, 120, 60, 240, 300]
    directions = [(math.cos(math.radians(v)), -math.sin(math.radians(v))) for v in angles]

    def leader_penalty(start, end):
        dx, dy = end[0]-start[0], end[1]-start[1]
        steps = int(math.hypot(dx, dy)/3)
        for k in range(1, steps):
            if mask.getpixel((round(start[0]+k*dx/steps), round(start[1]+k*dy/steps))):
                return 90
        return 0

    positions = {}
    for i in np.argsort(-crowded, kind="stable"):
        number = list(centers)[i]
        x, y = centers[number]
        half_width = math.ceil(font(20, True).getlength(number)/2) + 7
        half_height = 15
        best = None
        for gap in range(radius + 8, 700, 11):
            if best and gap > best[0]:
                break
            for dx, dy in directions:
                cx, cy = round(x+dx*(gap+half_width)), round(y+dy*(gap+half_height))
                rect = (cx-half_width, cy-half_height, cx+half_width, cy+half_height)
                x0, y0, x1, y1 = rect
                if x0 < left or y0 < top or x1 >= right or y1 >= bottom:
                    continue
                if mask.crop((x0-3, y0-3, x1+4, y1+4)).getbbox():
                    continue
                end = max(x0, min(x, x1)), max(y0, min(y, y1))
                angle = math.atan2(end[1]-y, end[0]-x)
                start = (round(x+math.cos(angle)*(radius+4)), round(y+math.sin(angle)*(radius+4)))
                crossing = leader_penalty(start, end)
                darkness = 255 - gray.crop(rect).resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
                score = math.dist((x, y), end) + crossing + 0.65*darkness
                if best is None or score < best[0]:
                    best = score, start, end, rect
        if best is None:
            raise ValueError(f"Unable to place label {number}")
        _, start, end, rect = best
        labels.rectangle(rect, fill=255)
        labels.line((start, end), width=3, fill=255)
        positions[number] = start, end, rect
    return positions


def overview(source, entries, page):
    panel = entries[0]["panel"]
    box, zoom, authors, description = PANELS[panel]
    left, top, right, bottom = box
    tile = source.crop(box)
    scale = zoom*STEP
    width, height = tile.width*zoom, tile.height*zoom
    # Extra room for the row and column letters and a key.
    x0, y0 = 67, 181
    out = Image.new("RGB", (width+2*x0, height+y0+149), PAPER)
    draw = ImageDraw.Draw(out)
    page_header(draw, out.width, f"Fig. {panel}   /   {description}",
                f"{authors} (1981)   ·   USGS Professional Paper 1250, p. {page}   ·   Mount St. Helens, 18 May 1980",
                f"{len(entries)} candidates")
    out.paste(tile.resize((width, height), Image.Resampling.NEAREST), (x0, y0))
    draw.rectangle((x0-1, y0-1, x0+width, y0+height), outline=LINE, width=1)
    for start in range(0, width, scale):
        center = x0 + (start+min(width, start+scale))//2
        for y in (y0-31, y0+height+30):
            label(draw, center, y, chr(65+start//scale), 26, SLATE, True, "mm")
            draw.line((x0+start, y-13, x0+start, y+13), fill=SLATE, width=2)
    for start in range(0, height, scale):
        center = y0 + (start+min(height, start+scale))//2
        for x in (x0-34, x0+width+33):
            label(draw, x, center, str(1+start//scale), 26, SLATE, True, "mm")
            draw.line((x-13, y0+start, x+13, y0+start), fill=SLATE, width=2)
    centers = {e["number"]: (round(x0 + zoom*(e["x"]-left+.5)-.5),
                              round(y0 + zoom*(e["y"]-top+.5)-.5)) for e in entries}
    radius = {244: 16, 261: 23, 355: 17}.get(panel, 12)
    positions = layout(out, centers, radius, (x0+6, y0+6, x0+width-6, y0+height-6))
    for e in entries:
        number, ink = e["number"], COLOR[e["state"]]
        start, end, rect = positions[number]
        cx, cy = centers[number]
        e.update(overlay_x=cx, overlay_y=cy, ring_px=radius, label_x=(rect[0]+rect[2])//2,
                 label_y=(rect[1]+rect[3])//2)
        draw.line((start, end), width=5, fill=WHITE)
        draw.line((start, end), width=3, fill=ink)
    for e in entries:
        number, ink = e["number"], COLOR[e["state"]]
        x, y = centers[number]
        for r, col in ((radius+1, WHITE), (radius, ink)):
            draw.ellipse((x-r, y-r, x+r, y+r), outline=col, width=4 if col == WHITE else 3)
        draw.rounded_rectangle(positions[number][2], radius=6, fill=ink, outline=WHITE, width=1)
        label(draw, e["label_x"], e["label_y"]-1, number, 20, WHITE, True, "mm")
    for i, (color, term) in enumerate([(ACCEPT, "Included"), (HOLD, "Held"), (DOT, "Unlinked map symbol")]):
        start = 71 + 342*i
        draw.rectangle((start, out.height-60, start+28, out.height-32), fill=color)
        label(draw, start+44, out.height-58, term, 24, NAVY, True)
    prefix = ("M" if zoom == 2 else "") + str(panel) + "–"
    label(draw, out.width-76, out.height-57,
          f"ID prefix {prefix}     ·     {zoom}×    ·    Grid spacing {STEP} source pixels", 23, SLATE, False, "rt")
    return out


def triangle(draw, x, y, direction, color=SLATE):
    tips = {"R": [(-10, -6), (-10, 6)], "L": [(10, -6), (10, 6)],
            "D": [(-6, -10), (6, -10)], "U": [(-6, 10), (6, 10)]}
    draw.polygon([(x, y)] + [(x+dx, y+dy) for dx, dy in tips[direction]], fill=color)


def marker_card(out, source, e, mark, x, y):
    draw = ImageDraw.Draw(out)
    ink = COLOR[e["state"]]
    draw.rounded_rectangle((x, y, x+480, y+320), fill=WHITE, outline=LINE, radius=11, width=2)
    label(draw, x+18, y+14, e["id"], 22, ink, True)
    label(draw, x+466, y+18, f"Grid {e['grid']}    ·    ({e['x']}, {e['y']})", 17, SLATE, False, "rt")
    a, b = e["x"], e["y"]
    native = source.crop((a-34, b-34, a+35, b+35))
    out.paste(native, (x+23, y+58))
    x0, y0 = x+256, y+61
    out.paste(native.resize((207, 207), Image.Resampling.NEAREST), (x0, y0))
    draw.rectangle((x0-1, y0-1, x0+207, y0+207), outline=LINE)
    triangle(draw, x0+103, y0-2, "D", ink)
    triangle(draw, x0-2, y0+103, "R", ink)
    triangle(draw, x0+103, y0+209, "U", ink)
    triangle(draw, x0+209, y0+103, "L", ink)
    label(draw, x+110, y+69, "1× native", 17, SLATE, True)
    label(draw, x+110, y+99, "3× at right", 17, SLATE)
    symbol = f"Ring {mark['section']}" if mark["section"] else "Point candidate"
    label(draw, x+21, y+146, symbol, 20, NAVY, True)
    if mark["section"]:
        detail = f"Linked to Fig. 247, section {mark['section']}."
    else:
        detail = (mark["note"] or "No printed depth at this point.")
        detail = detail[0].upper() + detail[1:]
    paragraph(draw, x+21, y+179, 205, detail, 17, 3)
    label(draw, x+21, y+250, f"{float(mark['latitude']):.4f}° N", 17, SLATE)
    label(draw, x+21, y+278, f"{-float(mark['longitude']):.4f}° W", 17, SLATE)
    links = mark["associated_columns"]
    label(draw, x+359, y+290, links or "No linked log", 17, ink, True, "mm")


def reading_card(out, source, e, c, x, y):
    """A native vertical window beside enlarged, unretouched boundary crops."""
    draw = ImageDraw.Draw(out)
    ink = COLOR[e["state"]]
    draw.rounded_rectangle((x, y, x+768, y+942), fill=WHITE, outline=LINE, radius=12, width=2)
    label(draw, x+23, y+20, e["id"], 28, ink, True)
    label(draw, x+745, y+25, STATUS[c["status"]], 22, ink, True, "rt")
    label(draw, x+23, y+69, f"Grid {e['grid']}   ·   ({e['x']}, {e['y']})   ·   Centimetres", 19, SLATE)
    label(draw, x+745, y+69, c["layers"], 19, NAVY, True, "rt")
    a, b = e["x"], e["y"]
    resolved = bool(c["top_first_px"])
    low = int(c["base_last_px"]) if resolved else b+30
    # A native strip shows neighbouring patterns and the entire measured span.
    start = b - 42
    stop = max(low+45, start+180)
    if stop-start > 790:
        raise ValueError(f"Section taller than the native strip {e['id']}")
    native = source.crop((a-96, start, a+97, stop))
    x0, y0 = x+32, y+132
    out.paste(native, (x0, y0))
    draw.rectangle((x0-1, y0-1, x0+193, y0+native.height), outline=LINE)
    label(draw, x0+96, y0-24, "1×", 17, SLATE, True, "mb")
    triangle(draw, x0+96, y0-2, "D", ink)
    if resolved:
        for edge in ("top", "base"):
            yy = (int(c[edge+"_first_px"])+int(c[edge+"_last_px"]))/2
            triangle(draw, x0+195, y0+round(yy-start), "L", ink)
    x1, y1 = x+280, y0
    label(draw, x1+219, y1-24, "3×   /   Contacts", 17, SLATE, True, "mb")
    triangle(draw, x1+220, y1-2, "D", ink)
    windows = [(b-60, b+81)] if low-b <= 20 else [(b-26, b+40), (low-36, low+30)]
    if 20 < low-b < 95:
        windows = [(b-23, b+118)]
    for k, (u, v) in enumerate(windows):
        crop = source.crop((a-73, u, a+74, v))
        yy = y1 + k*224
        out.paste(crop.resize((441, (v-u)*3), Image.Resampling.NEAREST), (x1, yy))
        draw.rectangle((x1-1, yy-1, x1+441, yy+(v-u)*3), outline=LINE)
        if resolved:
            for index, edge in enumerate(("top", "base")):
                if len(windows) > 1 and k != index:
                    continue
                contact = (int(c[edge+"_first_px"])+int(c[edge+"_last_px"]))/2
                ytick = yy+round((contact-u)*3+1)
                triangle(draw, x1-2, ytick, "R", ink)
                triangle(draw, x1+443, ytick, "L", ink)
    y2 = y + 585
    x2 = x+252
    if resolved:
        label(draw, x2, y2, f"Line spans   {c['top_first_px']}–{c['top_last_px']}   /   "
              f"{c['base_first_px']}–{c['base_last_px']} px", 19, SLATE)
        label(draw, x2, y2+32, f"Centre {c['centre_cm']} cm   ·   Second read {float(c['independent_cm']):.2f} cm",
              19, SLATE)
        label(draw, x2, y2+64, f"Reading bracket    {c['reading_min_cm']}–{c['reading_max_cm']} cm", 20, NAVY, True)
    else:
        label(draw, x2, y2, "Neither reader resolved a separate cap.", 19, SLATE)
    derivation = {"interval": f"{c['value_cm']}–{c['upper_cm']} cm",
                  "lower_limit": f"≥ {c['value_cm']} cm", "": "No additional input"}[c["kind"]]
    label(draw, x2, y2+110, ("Input    " if c["kind"] else "") + derivation, 23, ink, True)
    label(draw, x2, y2+156, c["marks"], 20, SLATE, True)
    paragraph(draw, x2, y2+192, 491, c["reason"], 19, 6)


def card_sheet(source, entries, ledger, page, index, count):
    e = entries[0]
    on_map = e["scale"] == 2
    width, height, cols = (496, 336, 4) if on_map else (786, 960, 3)
    rows = math.ceil(len(entries)/cols)
    out = Image.new("RGB", (cols*width+16, rows*height+134), PAPER)
    draw = ImageDraw.Draw(out)
    term = "Map evidence" if on_map else "Measured sections"
    refs = ("A symbol alone supplies no thickness. Inspect the linked sections." if on_map
            else "Marginal pointers show contact picks. A gap between enlargements omits the middle of a thick bed.")
    page_header(draw, out.width, f"Fig. {e['panel']}   /   {term}", f"USGS PP 1250, p. {page}    ·    {refs}",
                f"Sheet {index} of {count}")
    for i, e in enumerate(entries):
        xx, yy = 16 + i%cols * width, 133 + i//cols * height
        fn = marker_card if on_map else reading_card
        fn(out, source, e, ledger[e["id"]], xx, yy)
    return out


def phase_sheets(source_folder, audit_folder, marks, scans):
    """Show the displacement check at the Fig. 359 candidates and western controls."""
    rows = [r for r in marks if r["map"] == "355" and
            (r["associated_columns"] or r["mark"] in {"M355-004", "M355-008", "M355-012"})]
    source = {k: Image.open(source_folder / scans[v]) for k, v in PLATES.items()}
    inventory = {(r["mark"], int(r["figure"]), r["ink"]): r for r in read_csv(audit_folder / "phase-ink.csv")}
    headers = ["355   All", "356   A3", "358   B", "358   Pumice size", "361   C", "362   D"]
    n = 10
    for start in range(0, len(rows), n):
        block = rows[start:start+n]
        out = Image.new("RGB", (2080, 215+178*len(block)), PAPER)
        draw = ImageDraw.Draw(out)
        page_header(draw, out.width, "Do the colored symbols align across maps?",
                    "Black frame transfer at top and left    ·    Ink-pattern alignment at bottom and right    ·    2× native pixels",
                    f"{block[0]['mark']} – {block[-1]['mark']}")
        for j, title in enumerate(headers):
            label(draw, 394+j*307, 157, title, 24, NAVY, True, "mm")
        for i, row in enumerate(block):
            y0 = 205 + 178*i
            draw.rounded_rectangle((16, y0-16, out.width-16, y0+151), fill=WHITE, outline=LINE, radius=8)
            label(draw, 35, y0+22, row["mark"], 23, NAVY, True)
            name = row["associated_columns"].replace("359-", "") or "PLSS check"
            label(draw, 35, y0+67, name, 20, SLATE)
            for j, (panel, color, _) in enumerate(CHANNELS):
                item = inventory[(row["mark"], panel, color)]
                cx, cy = int(item["original_x"]), int(item["original_y"])
                dx, dy = int(item["shifted_x"])-cx, int(item["shifted_y"])-cy
                x0 = 261+j*307
                crop = source[panel].crop((cx-66, cy-33, cx+67, cy+34))
                out.paste(crop.resize((266, 134), Image.Resampling.NEAREST), (x0, y0))
                draw.rectangle((x0-1, y0-1, x0+266, y0+134), outline=LINE)
                triangle(draw, x0+133, y0-2, "D", NAVY)
                triangle(draw, x0-2, y0+67, "R", NAVY)
                adjusted = HOLD if color == "red" else ACCEPT
                triangle(draw, x0+133+2*dx, y0+136, "U", adjusted)
                triangle(draw, x0+268, y0+67+2*dy, "L", adjusted)
        yield f"phase-{1+start//n:02}.png", out
    for image in source.values():
        image.close()


def wheat_plate(source_folder, audit_folder):
    """Keep later, rain-affected wheat-field depths separate from both fits."""
    left, top, right, bottom = 330, 418, 1800, 3040
    canvas = Image.new("RGB", (2060, bottom-top+190), PAPER)
    draw = ImageDraw.Draw(canvas)
    page_header(draw, canvas.width, "Six wheat fields south of Ritzville",
                "Gough et al.  •  USGS PP 1250, Fig. 447  •  Mid-June 1980 survey  •  External check only", "p. 762")
    with Image.open(source_folder / "pp1250-p762.png") as source:
        canvas.paste(source.crop((left, top, right, bottom)).convert("RGB"), (24, 148))
    x0 = 1524
    label(draw, x0, 174, "Locations and ash depths", 29, bold=True)
    label(draw, x0, 234, "Field             x, y (native px)           Depth", 22, SLATE)
    fields = read_csv(source_folder / "ritzville-sites.csv")
    controls = read_csv(audit_folder / "ritzville-registration.csv")
    for i, r in enumerate(fields):
        x, y = int(r["x_px"]), int(r["y_px"])
        draw.circle((24+x-left, 148+y-top), 18, outline=ACCEPT, width=4)
        label(draw, x0, 282+48*i, r["field"], 25, ACCEPT, True)
        label(draw, x0+127, 282+48*i, f"{x}, {y}", 23)
        label(draw, x0+483, 282+48*i, r["figure447_mm"] + " mm", 24, NAVY, True, "rt")
    paragraph(draw, x0, 605, 480, "Green rings identify fields. Table 108 on p. 776 reports the same depth "
              "for both sites in A, C, D and F. Each pair represents one mapped location.", 23, 6)
    label(draw, x0, 842, "Registration checks", 29, bold=True)
    label(draw, x0, 902, "Fit  •  4 ticks and 3 bends", 23, DOT, True)
    label(draw, x0, 944, "Check  •  13 county bends", 23, HOLD, True)
    label(draw, x0, 1025, "Landmark", 21, SLATE)
    label(draw, x0+483, 1025, "x, y (native px)", 21, SLATE, anchor="rt")
    for i, r in enumerate(controls):
        x, y = int(r["x_px"]), int(r["y_px"])
        ink = DOT if r["role"] == "fit" else HOLD
        draw.circle((24+x-left, 148+y-top), 6, outline=ink, width=3)
        label(draw, x0, 1070+41*i, r["label"], 21, ink, True)
        label(draw, x0+483, 1070+41*i, f"{x}, {y}", 21, NAVY, anchor="rt")
    paragraph(draw, x0, 1932, 480, "Coordinates use the original page, starting at zero in the upper left. "
              "Compare the graticule and bends with the reconstructed positions in the registration ledger.", 23, 7)
    paragraph(draw, x0, 2168, 480, "Open circles report precipitation in mm. Lines show isopachs from the "
              "earlier survey. Neither supplies ash depths for these six fields.", 23, 6)
    paragraph(draw, x0, 2418, 480, "The mapped endpoints are about 88 km apart. The text calls this a "
              "75 km transect. The external check evaluates both scales.", 23, 6)
    return canvas


def observer_map(source_folder, audit_folder):
    """Retain the source's own number-and-bearing codes on the marked map."""
    raw = read_csv(source_folder / "observer-sites.csv")
    locations = read_csv(audit_folder / "observer-locations.csv")
    places = read_csv(audit_folder / "observer-registration.csv")
    left, top, right, bottom = 204, 861, 2448, 3055
    canvas = Image.new("RGB", (2850, bottom-top+188), PAPER)
    draw = ImageDraw.Draw(canvas)
    page_header(draw, canvas.width, "Eyewitnesses near Mount St. Helens",
                "Rosenbaum and Waitt  •  USGS PP 1250, Fig. 35  •  Initial positions, 18 May 1980", "p. 54")
    with Image.open(source_folder / "pp1250-p54.jpeg") as source:
        canvas.paste(source.crop((left, top, right, bottom)), (24, 148))
    x0 = 2314
    notes = {r["site"]: r for r in raw}
    label(draw, x0, 175, "Site", 23, bold=True)
    label(draw, x0+128, 175, "Native pixels", 23, bold=True)
    label(draw, x0+495, 175, "Report", 23, bold=True, anchor="rt")
    for i, row in enumerate(locations):
        x, y = int(row["x_px"]), int(row["y_px"])
        status = notes[row["site"]]["evidence"].replace("_", " ")
        ink = ACCEPT if status == "estimate" else DOT
        draw.circle((24+x-left, 148+y-top), 14, outline=ink, width=3)
        label(draw, x0, 238+51*i, row["site"], 22, ink, True)
        label(draw, x0+128, 238+51*i, f"{x}, {y}", 20)
        if status == "unquantified absence":
            status = "no visible ash"
        label(draw, x0+495, 238+51*i, status, 20, ink, False, "rt")
    paragraph(draw, x0, 1320, 490, "Green rings mark approximate thickness reports. Other accounts "
              "include people who moved and observations from aircraft. The aircraft over the crater is 0.", 22, 7)
    label(draw, x0, 1540, "Map controls", 28, bold=True)
    for i, row in enumerate(places):
        x, y = int(row["x_px"]), int(row["y_px"])
        ink = NAVY if row["role"] == "fit" else HOLD
        draw.rectangle((24+x-left-8, 148+y-top-8, 24+x-left+8, 148+y-top+8), outline=ink, width=2)
        label(draw, x0, 1606+49*i, row["place"], 21, ink, True)
        label(draw, x0+495, 1606+49*i, f"{x}, {y}", 20, ink, False, "rt")
    paragraph(draw, x0, 2080, 490, "Navy squares are the five summit controls. Orange squares mark the "
              "four independent lake checks. Use the original p. 54 for the unmarked map.", 22, 7)
    return canvas


def extra_cards(source_folder, panel):
    """Close-ups for the external campaigns. No original map pixels are overdrawn."""
    if panel == 35:
        title, image_file = "Eyewitness locations", "pp1250-p54.jpeg"
        data = [r for r in read_csv(source_folder / "observer-sites.csv") if r["x_px"]]
        rows = [(r["site"], r["x_px"], r["y_px"], r["field_note"]) for r in data]
        n = 3
    else:
        title, image_file = "Agricultural fields", "pp1250-p762.png"
        data = read_csv(source_folder / "ritzville-sites.csv")
        rows = [(r["field"], r["x_px"], r["y_px"],
                 f"Depth {r['figure447_mm']} mm. See Table 108, p. 776, for {r['sites']}.") for r in data]
        n = 2
    canvas = Image.new("RGB", (n*645+18, math.ceil(len(rows)/n)*314+160), PAPER)
    draw = ImageDraw.Draw(canvas)
    page_header(draw, canvas.width, title, "USGS PP 1250  •  Original pixels at left  •  3× at right  •  External only",
                f"Fig. {panel}")
    with Image.open(source_folder / image_file) as scan:
        for i, (name, col, line, note) in enumerate(rows):
            x, y = 18 + 645*(i%n), 140 + 314*(i//n)
            draw.rounded_rectangle((x, y, x+626, y+298), fill=WHITE, outline=LINE, radius=9, width=2)
            a, b = int(col), int(line)
            native = scan.crop((a-38, b-38, a+39, b+39)).convert("RGB")
            canvas.paste(native, (x+23, y+25))
            label(draw, x+120, y+30, name, 28, NAVY, True)
            label(draw, x+120, y+76, f"({a}, {b})", 20, DOT)
            paragraph(draw, x+23, y+128, 320, note, 19, 6)
            x0, y0 = x+370, y+32
            canvas.paste(native.resize((231, 231), Image.Resampling.NEAREST), (x0, y0))
            draw.rectangle((x0-1, y0-1, x0+231, y0+231), outline=LINE)
            triangle(draw, x0+115, y0-2, "D", DOT)
            triangle(draw, x0-2, y0+115, "R", DOT)
            triangle(draw, x0+115, y0+233, "U", DOT)
            triangle(draw, x0+233, y0+115, "L", DOT)
    return canvas


def render(source_folder, audit_folder):
    """Yield each plate once. Markdown and the CSV index follow the images."""
    scans = {int(r["printed_page"]): r["filename"] for r in read_csv(source_folder / "scans.csv")}
    marks = read_csv(audit_folder / "map-marks.csv")
    cols = read_csv(audit_folder / "columns.csv")
    ledger = {r["mark"]: r for r in marks}
    ledger.update({r["section"]: r for r in cols})
    refs, contents = [], {}
    for panel, page in [(244, 423), (247, 427), (261, 446), (259, 442), (355, 604), (359, 609)]:
        with Image.open(source_folder / scans[page]) as image:
            source = image.convert("RGB")
        entries = list(figure_entries(panel, marks, cols))
        on_map = panel in (244, 261, 355)
        full_name = f"numbered-{panel}." + ("jpg" if on_map else "png")
        contents[panel] = (full_name, page, scans[page])
        yield full_name, overview(source, entries, page)
        n = 20 if on_map else 6
        for i, start in enumerate(range(0, len(entries), n), 1):
            group = entries[start:start+n]
            name = f"fig-{panel}-{i:02}.png"
            for entry in group:
                entry.update(sheet=name, numbered=full_name, page=page)
            yield name, card_sheet(source, group, ledger, page, i, math.ceil(len(entries)/n))
        refs.extend(entries)
    yield from phase_sheets(source_folder, audit_folder, marks, scans)
    yield "ritzville.png", wheat_plate(source_folder, audit_folder)
    yield "ritzville-fields.png", extra_cards(source_folder, 447)
    yield "observers.jpg", observer_map(source_folder, audit_folder)
    yield "observer-sites.png", extra_cards(source_folder, 35)
    yield "plate-index.csv", csv_bytes(list(refs[0]), refs)
    yield "VISUAL-CHECK.md", plate_links(audit_folder, guide(refs, contents, ledger)).encode()


def guide(refs, contents, ledger):
    """Every station and held candidate has a direct, native-pixel evidence link."""
    prefix = "../../../sources/mount-st-helens-1980/reinspection"
    links = {r["id"]: f"[{r['id']}](figures/{r['sheet']})" for r in refs}
    lines = [
        "# Reading the May 18 field records",
        "",
        "Find an ID below. Select it to see the original pixels and their enlargement. "
        "A map ID uses its figure number and the suffix on the numbered plate. "
        "Numbers can have gaps because the review rejected some apparent points as linework or type. "
        "The S suffix series records a second search for obscured marks. "
        "All 59 logs and 561 map candidates have cards, including every held record.",
        "",
        "Teal marks an accepted column or its station. Orange marks a held column or candidate station. "
        "Blue marks a point without a linked column. A map symbol alone supplies no thickness. "
        "See the [decisions and both readings](columns.csv), [map inventory](map-marks.csv), "
        "[plate coordinates](plate-index.csv), [source record](" + prefix + "/README.md) and [review](README.md).",
        "",
        "The numbered plates put rings on the scan. On the cards, pointers remain outside the native crop. "
        "The contact sheets use threefold nearest-neighbour enlargement. A white gap between the two "
        "enlargements on a thick column omits its middle. The full native strip at left preserves the span. "
        "Coordinates count pixels from zero at upper left, increasing right and down. Each grid cell spans "
        "320 native pixels per axis, starting at the crop origin in the plate index.",
        "",
        "## Plates and legends",
        "",
        "| Figure | Page | Native USGS source | Numbered copy | Evidence |",
        "|---|---:|---|---|---|",
    ]
    for panel, (name, page, file) in contents.items():
        lines.append(f"| {panel} | {page} | [Original]({prefix}/{file}) | "
                     f"[Overlay](figures/{name}) | {PANELS[panel][3]} |")
    lines += ["", "The caption for Fig. 259 continues on [p. 443](" + prefix + "/pp1250-p443.png). "
              "The legends and scales are inside the original figures. "
              "The Randle field account appears on [p. 446](" + prefix + "/pp1250-p446.jpeg).",
              "", "The [Ritzville wheat fields](figures/ritzville.png) provide an external check "
              "on the distal map. Their [source map](" + prefix + "/pp1250-p762.png) "
              "and [depth table](" + prefix + "/pp1250-p776.png) are separate from the fitted survey. "
              "Compare the [six field cards](figures/ritzville-fields.png).",
              "", "The [eyewitness map](figures/observers.jpg) keeps the original numbering from "
              "[Fig. 35](" + prefix + "/pp1250-p54.jpeg). Review all [21 map positions](figures/observer-sites.png), "
              "[unmapped reports](" + prefix + "/observer-sites.csv) and [field decisions](OBSERVERS.md).",
              "", "## Held sections", ""]
    for status in ("unresolved", "position", "overlap"):
        group = [links[r["id"]] for r in refs if ledger[r["id"]].get("status") == status]
        lines += [f"**{STATUS[status]} ({len(group)})**  " + " · ".join(group), ""]
    for panel in contents:
        on_map = panel in (244, 261, 355)
        group = [r for r in refs if r["panel"] == panel]
        lines.extend([f"## Figure {panel}", "", f"[Numbered plate](figures/{contents[panel][0]}) "
                      f"· [Source]({prefix}/{contents[panel][2]}) · {len(group)} candidates", "",
                      "| Evidence card | Grid | Source x, y | Decision | Related evidence |",
                      "|---|---|---|---|---|"])
        for r in group:
            row = ledger[r["id"]]
            if on_map:
                decision = {"read": "See accepted column", "held": "Held", "unlinked": "No reading"}[r["state"]]
                related = row["associated_columns"]
            else:
                decision = STATUS[row["status"]]
                related = row["marks"]
            joined = " · ".join(links[k] for k in related.split())
            lines.append(f"| {links[r['id']]} | {r['grid']} | {r['x']}, {r['y']} | {decision} | {joined} |")
        lines.append("")
    return "\n".join(lines)


def figures(source_folder, audit_folder, verify):
    """Rebuild all figures with the locked font and Pillow versions."""
    from io import BytesIO

    receipts = []

    def write(path, data):
        if verify:
            if path.read_bytes() != data:
                raise ValueError(f"Figure replay differs at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    for name, payload in render(source_folder, audit_folder):
        if isinstance(payload, bytes):
            write(audit_folder / name, payload)
            continue
        stream = BytesIO()
        if name.endswith(".jpg"):
            payload.save(stream, format="JPEG", quality=87, subsampling=0)
        else:
            payload.save(stream, format="PNG")
        raw = stream.getvalue()
        write(audit_folder / "figures" / name, raw)
        receipts.append(dict(filename=name, width=payload.width, height=payload.height,
                             bytes=len(raw), sha256=sha256(raw).hexdigest()))
        payload.close()
    write(audit_folder / "figure-hashes.csv", csv_bytes(list(receipts[0]), receipts))
