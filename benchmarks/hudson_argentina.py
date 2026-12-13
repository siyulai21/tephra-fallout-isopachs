"""Recover the Argentine observations without copying a pooled range into local beds."""
from collections import Counter
from hashlib import sha256
from math import hypot

from PIL import Image, ImageDraw
from pyproj import Transformer

from benchmarks.european_airfall import ROOT, SOURCE, accept, hold, json_bytes, read_csv, record
from benchmarks.nz_airfall import font, png
from benchmarks.sakurajima_satsuma import csv_bytes

DATA = SOURCE / "hudson-1991"
AUDIT = ROOT / "data/audits/hudson-1991/argentina"
PLATE = DATA / "Streeter-2020-F8.jpg"
PICKS = DATA / "Streeter-2020-F8.csv"
CRS = Transformer.from_crs("ESRI:102015", "EPSG:4326", always_xy=True)
LEGEND = {
    "black": ("Tephra layer", "unclear_thickness", "See pooled H91-G01. No local value, contacts or retention test."),
    "grey": ("Tephra present (no layer)", "dispersed_no_continuous_bed",
             "No coherent bed. Mixing and deflation preclude an upper limit on initial loading."),
    "white": ("Tephra absent", "inspected_no_bed",
              "No ash observed in 2020. No proof of an intact surface or known recovery threshold."),
}


def position(x, y):
    # Main panel only. Tick centres, pixels from upper left. Easting and northing in metres.
    east = -900000 + (x - 764) * 50000 / (1132.5 - 764)
    north = -1650000 - (y - 239) * 50000 / (608.5 - 239)
    return CRS.transform(east, north)


def argentina(rows):
    controls = []
    for r in read_csv(DATA / "Argentina-controls.csv"):
        x, y = float(r["x_px"]), float(r["y_px"])
        lon, lat = position(x, y)
        a, b = CRS.transform(lon, lat, direction="INVERSE")
        u, v = CRS.transform(float(r["longitude"]), float(r["latitude"]), direction="INVERSE")
        residual = hypot(a-u, b-v)
        if residual > 1000:
            raise ValueError("Check projection against " + r["place"])
        controls.append(dict(**r, map_lon=f"{lon:.6f}", map_lat=f"{lat:.6f}",
                             map_residual_m=round(residual)))
    marks = read_csv(PICKS)
    if [r["id"] for r in marks] != [f"H91-S{i:02d}" for i in range(1, 23)]:
        raise ValueError("Figure 8 inventory differs")
    if (Counter(r["fill"] for r in marks[:14]) != {"black": 3, "white": 9, "grey": 2}
            or Counter(r["fill"] for r in marks[14:]) != {"grey": 5, "white": 3}):
        raise ValueError("Check the overlapping symbols and the Ruta 40 text discrepancy")
    for i, r in enumerate(marks, 1):
        if r["fill"] != r["second_reading"]:
            raise ValueError("Unresolved mark " + r["id"])
        x, y = float(r["x_px"]), float(r["y_px"])
        lon, lat = position(x, y)
        transect = "Los Antiguos–Perito Moreno" if i <= 14 else "Ruta 40 south of Perito Moreno"
        literal, reading, reason = LEGEND[r["fill"]]
        row = record(r["id"], f"{transect} S{i:02d}", f"{lon:.6f}", f"{lat:.6f}", "",
                     "2020 preservation survey", "Streeter, Cutler & Lawson (2020) p. 12 Fig. 8 "
                     + ("§4.3.2" if i <= 14 else "§4.3.1") + f" ({x:g}, {y:g}) px",
                     literal + ". " + r["note"])
        if i > 14:
            reason += " Map has five grey symbols vs four positives in text. No coherent layer at any stop."
        hold(row, reading, reason)
        rows.append(row)
    for r in read_csv(DATA / "Argentina-records.csv"):
        row = record(r["id"], r["site"], r["longitude"], r["latitude"], r["raw_cm"],
                     r["source_class"], r["reference"], r["profile"])
        if r["reading"] == "measurement":
            accept(row, "measurement", r["raw_cm"], r["decision"])
        elif r["id"] in {"H91-LA20", "H91-CV2"}:
            hold(row, r["reading"], r["decision"], "H91-LA91")
        else:
            hold(row, r["reading"], r["decision"])
        rows.append(row)
    return {AUDIT / "registration.csv": csv_bytes(list(controls[0]), controls)}


def mark(draw, x, y, a, b, label, size, radius):
    length = hypot(a-x, b-y)
    start = x + radius*(a-x)/length, y + radius*(b-y)/length
    draw.line([start, (a, b)], fill="#922e63", width=2)
    draw.rounded_rectangle((a-18, b-11, a+18, b+11), radius=4, fill="#852151")
    draw.text((a, b), label, fill="white", font=font(size), anchor="mm")


def figures():
    image = Image.open(PLATE).convert("RGB")
    plate = image.copy()
    marks = read_csv(PICKS)
    labels = ImageDraw.Draw(plate)
    index = []
    for start, end in [(0, 8), (8, 14), (14, 22)]:
        sheet = Image.new("RGB", (1360, (end-start)//2 * 221), "#f4f6fa")
        draw = ImageDraw.Draw(sheet)
        name = f"S{start+1:02d}-S{end:02d}.png"
        for j, r in enumerate(marks[start:end]):
            x, y = float(r["x_px"]), float(r["y_px"])
            code = r["id"][-3:]
            mark(labels, x, y, int(r["label_x_px"]), int(r["label_y_px"]), code, 14, 9)
            left, top = j % 2 * 680 + 10, j // 2 * 221 + 10
            crop = image.crop((int(x)-24, int(y)-17, int(x)+24, int(y)+17))
            large = crop.resize((240, 170), Image.Resampling.NEAREST)
            for offset in (0, 244):
                sheet.paste(large, (left+offset, top+30))
            px, py = left+364+5*(x-int(x)), top+115+5*(y-int(y))
            mark(draw, px, py, left+364, top+45, code, 14, 10)
            draw.text((left, top), f"{r['id']}     Fig. 8    ({x:g}, {y:g}) px",
                      font=font(16), fill="#172b44")
            decision = {"black": ["Bed preserved", "Group H91-G01", "Local cm unknown"],
                        "grey": ["Ash dispersed", "No layer", "No upper bound"],
                        "white": ["Ash unseen", "Recovery unknown", "No upper bound"]}[r["fill"]]
            for k, label in enumerate([r["fill"].upper(), *decision, "Unfitted"]):
                draw.text((left+495, top+43+k*30), label, font=font(15), fill="#264660")
            index.append(f"| [{r['id']}]({name}) | {x:g}, {y:g} | {r['fill']} | {r['second_reading']} | "
                         f"{LEGEND[r['fill']][0]} | {r['note']} |")
        (AUDIT / name).write_bytes(png(sheet))
    (AUDIT / "numbered.png").write_bytes(png(plate))
    (AUDIT / "readings.md").write_text(
        "# January 2020 field checks in Argentina\n\n"
        "[Original and key](../../../sources/hudson-1991/Streeter-2020-F8.jpg) · "
        "[Numbered map](numbered.png) · [Interpretation and registration](README.md)\n\n"
        "Open an ID for the unmarked 5× crop and a pointer to the mark. S01–14 run east along "
        "the lake. S15–22 run south along Ruta 40. The second column gives native pixel coordinates. "
        "Both readings are a visual self-check on 13 December 2026.\n\n"
        "| Reading card | Pixel | First | Repeat | Legend | Overlap or location |\n"
        "|---|---|---|---|---|---|\n" + "\n".join(index) + "\n", encoding="utf-8")


def receipt():
    files = [PLATE, PICKS, AUDIT / "numbered.png", AUDIT / "readings.md",
             *(AUDIT / name for name in ("S01-S08.png", "S09-S14.png", "S15-S22.png"))]
    return json_bytes({p.name: sha256(p.read_bytes()).hexdigest() for p in files})
