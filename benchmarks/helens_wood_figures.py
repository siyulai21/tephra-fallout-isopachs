"""Locator plates and unmarked reading cards for the Wood order check."""
from hashlib import sha256
from io import BytesIO

from PIL import Image, ImageDraw

from benchmarks.european_airfall import read_csv
from benchmarks.helens_reinspection_figures import (
    ACCEPT, DOT, HOLD, LINE, NAVY, PAPER, SLATE, WHITE,
    label, page_header, paragraph, triangle,
)
from benchmarks.sakurajima_satsuma import csv_bytes

# Native page coordinates, including the original map and caption.
BOX = {
    "1": (0, 0, 4357, 3281),
    "2": (0, 0, 4357, 3281),
    "336": (120, 357, 3030, 2910),
    "338": (120, 1730, 3030, 4160),
}
INK = {"control": DOT, "withheld": ACCEPT, "disputed": HOLD}
ROLE = {"control": "Alignment", "withheld": "Check", "disputed": "Disputed"}


def display(plate):
    edition = "OFR 80-1078" if plate["figure"] in {"1", "2"} else "PP 1250"
    return f'{edition}   ·   Fig. {plate["figure"]}   ·   {plate["quantity"].capitalize()}'


def locator(image, plate, marks):
    """Separate the nearest overlapping pair by pointing from opposite sides."""
    fig = plate["figure"]
    left, top, right, bottom = BOX[fig]
    out = Image.new("RGB", (right-left, bottom-top+120), WHITE)
    out.paste(image.crop(BOX[fig]), (0, 120))
    draw = ImageDraw.Draw(out)
    page_header(draw, out.width, "Wood traverse   ·   Map order from south to north",
                "Only the Idaho traverse is numbered. The order is a proposed match to the table.",
                display(plate))
    for i, (role, text) in enumerate([("control", "Alignment"), ("withheld", "Check"), ("disputed", "Disputed")]):
        x = out.width - 1180 + 219*i
        draw.rounded_rectangle((x, 58, x+200, 102), 6, fill=INK[role])
        label(draw, x+100, 79, text, 21, WHITE, True, "mm")
    positions = []
    for i, r in enumerate(marks):
        ink = INK[r["role"]]
        x = int(r["x_px"]) - left
        y = int(r["y_px"]) - top + 120
        direction = -1 if i % 2 == 0 else 1
        if r["proposed_id"] in {"MSH-SW379", "MSH-SW370"}:
            direction = 1 if r["proposed_id"] == "MSH-SW379" else -1
        radius = 18 if fig in {"1", "2"} or r["mark"] == "plus" else 10
        tip, center = x + radius*direction, x + (radius+75)*direction
        if any(abs(center-u) < 62 and abs(y-v) < 29 for u, v in positions):
            raise ValueError(f"Overlapping lead labels in {r['id']}")
        positions.append((center, y))
        for color, width in ((WHITE, 5), (ink, 3)):
            draw.line((center, y, tip+10*direction, y), width=width, fill=color)
        triangle(draw, tip, y, "R" if direction < 0 else "L", ink)
        draw.rounded_rectangle((center-30, y-13, center+30, y+13), radius=5,
                               outline=WHITE, width=1, fill=ink)
        label(draw, center, y-1, r["id"].split("-")[1], 17, WHITE, True, "mm")
        r.update(left=left, top=top, overlay_x=x, overlay_y=y, tip_x=tip, tip_y=y)
    return out


def card(out, image, r, x, y):
    ink = INK[r["role"]]
    draw = ImageDraw.Draw(out)
    draw.rounded_rectangle((x, y, x+570, y+295), radius=12, fill=WHITE, outline=LINE, width=2)
    label(draw, x+19, y+17, r["id"], 23, ink, True)
    a, b = int(r["x_px"]), int(r["y_px"])
    label(draw, x+551, y+19, f"({a}, {b})    ·    {ROLE[r['role']]}", 19, SLATE, True, "rt")
    chip = image.crop((a-32, b-32, a+33, b+33))
    out.paste(chip, (x+20, y+63))
    draw.rectangle((x+19, y+62, x+85, y+128), outline=LINE)
    u, v = x+349, y+68
    out.paste(chip.resize((195, 195), Image.Resampling.NEAREST), (u, v))
    draw.rectangle((u-1, v-1, u+195, v+195), outline=LINE)
    triangle(draw, u+97, v-2, "D", ink)
    triangle(draw, u+97, v+197, "U", ink)
    triangle(draw, u-2, v+97, "R", ink)
    triangle(draw, u+197, v+97, "L", ink)
    literal = {"dot": "Filled dot", "circle": "Open circle", "plus": "Dusting (+)"}[r["mark"]]
    label(draw, x+101, y+72, literal, 20, NAVY, True)
    label(draw, x+101, y+105, "Native 1×    ·    right 3×", 17, SLATE)
    station = r["proposed_id"].removeprefix("MSH-")
    label(draw, x+20, y+146, f"By order  {station}  ·  {r['source_mm']} mm", 18, NAVY, True)
    note = r["note"] or ("The paper reports a dusting here." if r["mark"] == "plus" else
                         "No printed sample ID or local value.")
    paragraph(draw, x+20, y+180, 305, note, 17, 3)
    label(draw, x+20, y+257, f"Position gap    {float(r['position_gap_km']):.1f} km", 17, ink, True)


def contact_sheet(image, plate, marks):
    rows = (len(marks)+2)//3
    out = Image.new("RGB", (1800, 151 + 312*rows), PAPER)
    draw = ImageDraw.Draw(out)
    page_header(draw, out.width, "Station order   ·   Original pixels",
                "Millimetres come from the digital table. The unlabelled map symbols supply no thickness.", display(plate))
    for i, record in enumerate(marks):
        y, x = divmod(i, 3)
        card(out, image, record, 28+587*x, 144+312*y)
    return out


def figures(source, audit, verify):
    def save(name, data):
        if verify:
            if (audit / name).read_bytes() != data:
                raise ValueError(f"Wood evidence differs at {name}")
        else:
            (audit / name).write_bytes(data)

    marks = read_csv(audit / "marks.csv")
    receipts, ids = [], []
    for info in read_csv(source / "plates.csv"):
        fig = info["figure"]
        group = [r for r in marks if r["figure"] == fig]
        with Image.open(source / info["file"]) as scan:
            for prefix, draw in [("numbered", locator), ("cards", contact_sheet)]:
                name = f"{prefix}-{fig}.png"
                with draw(scan, info, group) as out:
                    stream = BytesIO()
                    out.save(stream, format="PNG", compress_level=4)
                    payload = stream.getvalue()
                    save(name, payload)
                    receipts.append(dict(file=name, width=out.width, height=out.height,
                                         bytes=len(payload), sha256=sha256(payload).hexdigest()))
        for record in group:
            ids.append({field: record[field] for field in ["id", "x_px", "y_px", "left", "top",
                                                           "overlay_x", "overlay_y", "tip_x", "tip_y"]}
                       | dict(image=info["file"], numbered=f"numbered-{fig}.png", sheet=f"cards-{fig}.png"))
    for key, rows in [("figure-hashes", receipts), ("plate-index", ids)]:
        save(key + ".csv", csv_bytes(list(rows[0]), rows))
