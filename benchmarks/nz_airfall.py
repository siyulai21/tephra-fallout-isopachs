"""Replay the Taupō Rn-C field register and Smith's phase-specific vent pick."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
import json
from math import cos, sin, tau
from pathlib import Path
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer

from benchmarks.european_airfall import ROOT, SOURCE, accept, hold, json_bytes, read_csv, record
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.sakurajima_satsuma import csv_bytes

SLUG = "taupo-232"
SRC = SOURCE / SLUG
AUDIT = ROOT / "data/audits" / SLUG
STEM = "taupo-232-smith-rnc"
SOURCE_DIGEST = "485ff81d27b268f684dabd399fc8c3f62e081b34886105658c840cb6558b071a"
DEFINITION = "Taupō eruption, Rotongaio ash subunit Rn-C only (phase 4 of Unit Y), primary airborne fallout."
# Inverse of NZMG (EPSG:27200), then NZGD49 to WGS 84 (2). Pin the
# published seven-parameter operation independently of local grid downloads.
NZMG = Transformer.from_pipeline(
    "+proj=pipeline +step +inv +proj=nzmg +lat_0=-41 +lon_0=173 +x_0=2510000 +y_0=6023150 "
    "+ellps=intl +step +proj=push +v_3 +step +proj=cart +ellps=intl "
    "+step +proj=helmert +x=59.47 +y=-5.04 +z=187.44 +rx=-0.47 +ry=0.1 +rz=-1.024 "
    "+s=-4.5993 +convention=coordinate_frame +step +inv +proj=cart +ellps=WGS84 "
    "+step +proj=pop +v_3 +step +proj=unitconvert +xy_in=rad +xy_out=deg"
)


def registration():
    grid = read_csv(SRC / "smith-grid.csv")
    controls = [g for g in grid if g["role"] == "fit"]
    px = np.array([[float(g["x_px"]), float(g["y_px"]), 1] for g in controls])
    metres = np.array([[int(g["east_m"]), int(g["north_m"])] for g in controls])
    matrix = np.linalg.lstsq(px, metres, rcond=None)[0]
    for g in grid:
        e, n = [float(g["x_px"]), float(g["y_px"]), 1] @ matrix
        g.update(mapped_e=f"{e:.1f}", mapped_n=f"{n:.1f}", residual_m="")
        if g["role"] in {"fit", "check"}:
            residual = np.hypot(e - int(g["east_m"]), n - int(g["north_m"]))
            g["residual_m"] = f"{residual:.1f}"
            if residual > 65:
                raise ValueError("Smith map registration displaced by over two pixels")
        elif g["role"] == "vent":
            vent = NZMG.transform(round(e, -2), round(n, -2))
    return matrix, vent, grid


def cm(mm):
    return format((Decimal(mm) / 10).normalize(), "f")


def review(row, i, raw, note, figure):
    if i == 165:
        if raw or note or figure["first_mm"] != figure["reread_mm"] or figure["reread_mm"] != "10-20":
            raise ValueError("Reopen the figure-only decision for Waiwhiowhio Road")
        lo, hi = map(cm, figure["reread_mm"].split("-"))
        row.update(source_class="Figure 4.14, Rn-C interval", source_value_cm=f"{lo}-{hi}")
        row["reference"] += " Thickness from Fig. 4.14, p. 162."
        accept(row, "interval", lo, "10–20 mm beside the 805 499 symbol. The table supplies the position. "
               "Smith restricts this map to primary grades 1–3 (p. 154).", hi)
    elif raw.isdigit():
        accept(row, "measurement", cm(raw), "Smith's screened primary Rn-C bed, measured in mm.")
    elif "-" in raw:
        lo, hi = raw.split("-")
        if lo == "0":
            accept(row, "upper_limit", cm(hi), "Only the positive ceiling of this local zero-to-maximum range constrains thickness.")
        else:
            accept(row, "interval", cm(lo), "Local Rn-C range in mm. Preserve both endpoints.", cm(hi))
    elif i in {1, 122}:
        hold(row, "occurrence_only" if i == 1 else "unresolved_horizon",
             "Fig. 4.14 shows >10 near sections 1 and 122 without a unique attachment. Both table cells are blank. "
             "Fig. 4.5A identifies Rn-C at 1 with dashed contacts, insufficient for a firm numerical endpoint.")
    elif i in {83, 96, 97, 146}:
        hold(row, "occurrence_only", "Trace on Fig. 4.14, tentative at 83. No measured thickness or calibrated trace ceiling.")
    elif raw in {"ab.", "ab"}:
        hold(row, "unresolved_horizon", "Reported absent. Neither local preservation nor a recognition threshold bounds original fall.")
    elif raw:
        raise ValueError(f"Unreviewed Rn-C entry: {raw}")
    elif i in {135, 136, 137, 138, 139, 174}:
        hold(row, "unresolved_horizon", "Ignimbrite erosion. Any surviving total or trace combines unidentified subunits and cannot bound Rn-C.")
    elif i in {65, 179, 196}:
        hold(row, "unresolved_horizon", "Lake effects obscure the original Rn-C bed. No quantified retained primary component.")
    elif i in {106, 149, 163, 192}:
        hold(row, "unclear_thickness", "Slope modification obscures primary thickness. No separately quantified Rn-C survives the grade screen.")
    elif i in {169, 175, 183, 184, 186}:
        hold(row, "unresolved_horizon", "Unresolved stratigraphy. No complete, primary enclosing package with a secure Rn-C contribution.")
    elif i == 140:
        hold(row, "unresolved_horizon", "Rotongaio ash unexposed. No inspection of the target horizon.")
    elif note:
        hold(row, "unclear_thickness", "Smith reports Rotongaio measurement impossible. No local Rn-C bound.")
    else:
        hold(row, "unresolved_horizon", "Blank C cell. No local Rn-C measurement, calibrated detection limit or identified retained component.")


def check_sources():
    signed = (SRC / "SHA256SUMS").read_bytes()
    if sha256(signed).hexdigest() != SOURCE_DIGEST:
        raise ValueError("Smith source manifest changed")
    for entry in signed.decode().splitlines():
        digest, name = entry.split("  ")
        if sha256((SRC / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Taupō source differs: {name}")


def build(plates=False):
    check_sources()
    matrix, vent, grid = registration()
    marks = read_csv(SRC / "smith-figure4-14.csv")
    if [m["id"] for m in marks] != [f"F{i:03}" for i in range(1, 200)]:
        raise ValueError("Missing or repeated Figure 4.14 candidates")
    rows = []
    for source in read_csv(SRC / "smith-appendix1.csv"):
        i = int(source["locality"])
        e, n = int(source["easting"]), int(source["northing"])
        # NZMS 260 abbreviated references repeat every 100 km. The entire
        # survey fits in one unambiguous window around the eastern lake.
        if not ((650 <= e or e <= 175) and 410 <= n <= 870):
            raise ValueError(f"Outside the registered survey at {i}")
        east = (2_800_000 if e <= 175 else 2_700_000) + 100 * e
        north = 6_200_000 + 100 * n
        lon, lat = NZMG.transform(east, north)
        raw, note = source["rn_c_mm"], source["section_note"]
        numerical = raw and raw[0].isdigit()
        original = "-".join(map(cm, raw.split("-"))) if numerical else ""
        reference = (f"Smith (1998), Appendix 1 p. {source['page']}, locality {i}, Rotongaio C. "
                     "https://doi.org/10.26021/8504")
        row = record(f"RNC-{i:03}", f"{i} {source['name']}", f"{lon:.9f}", f"{lat:.9f}",
                     original, "Primary grade 1–3" if numerical else note or raw or "Rn-C blank",
                     reference, f"{source['sheet']} {e:03} {n:03} (NZMS 260, 100 m)")
        row.update(appendix_rn_c_mm=raw, section_note=note, nzmg_e=east, nzmg_n=north)
        figure = marks[i - 1]
        x, y = float(figure["x_px"]), float(figure["y_px"])
        e1, n1 = [x, y, 1] @ matrix
        offset = np.hypot(e1 - east, n1 - north)
        if int(figure["locality"]) != i or offset > 300:
            raise ValueError(f"Recheck the register-to-plate join for {i}")
        if i == 165 and offset > 100:
            raise ValueError("Check map-derived Rn-C position")
        row.update(figure_id=figure["id"], figure_rn_c_mm=figure["reread_mm"],
                   figure_offset_m=f"{offset:.1f}" if i != 198 else "", figure_review=figure["review"])
        review(row, i, raw, note, figure)
        rows.append(row)
    if [r["id"] for r in rows] != [f"RNC-{i:03}" for i in range(1, 199)]:
        raise ValueError("Expected Smith localities 1 through 198 exactly once")
    counts = Counter(r["kind"] for r in rows if r["kind"])
    if counts != {"measurement": 137, "interval": 6, "upper_limit": 4}:
        raise ValueError(f"Unexpected Rn-C evidence inventory: {counts}")
    data = ROOT / "data/replay"
    files = publication_files(SLUG, vent, DEFINITION, rows, data / f"{STEM}-reported.csv", data / f"{STEM}-fitting.csv")
    # Additional Waikato and Mamaku occurrences lie outside Smith's Rn-C survey.
    ledger = AUDIT / "mamaku-occurrences.csv"
    archive = AUDIT / "archive-sites.json"
    probes = json.loads(files[archive])
    extra = read_csv(ledger)
    probes["sites"].extend(dict(s, longitude=float(s["longitude"]), latitude=float(s["latitude"])) for s in extra)
    files[archive] = json_bytes(probes)
    receipt = AUDIT / "provenance.json"
    info = json.loads(files[receipt])
    info.update(archive_records=len(probes["sites"]), rows_reviewed=len(rows) + len(extra),
                occurrence_ledger=f"audits/{SLUG}/{ledger.name}",
                occurrence_ledger_sha256=sha256(ledger.read_bytes()).hexdigest())
    files[receipt] = json_bytes(info)
    files[AUDIT / "registration.csv"] = csv_bytes(list(grid[0]), grid)
    with Image.open(SRC / "smith-fig4-14.png") as image:
        files.update(visual_check(image, marks, rows, grid, plates))
    return files


def png(im):
    buf = BytesIO()
    im.save(buf, format="PNG", compress_level=9)
    return buf.getvalue()


def font(size):
    from matplotlib import get_data_path
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"), size)


def numbered_map(image, marks, grid):
    """Reserve the printed dots before arranging labels on a 2× copy."""
    plate = image.resize((2 * image.width, 2 * image.height), Image.Resampling.NEAREST).convert("RGB")
    draw = ImageDraw.Draw(plate)
    face = font(18)
    centres = [(round(2*float(m["x_px"])), round(2*float(m["y_px"]))) for m in marks]
    ink = np.asarray(image.convert("L")) < 128
    boxes = [(x-17, y-17, x+17, y+17) for x, y in centres]
    choices = [(r, cos(a*tau/24), sin(a*tau/24)) for r in range(34, 354, 12) for a in range(24)]
    labels = []
    for mark, (x, y) in zip(marks, centres):
        best = None
        for r, dx, dy in choices:
            if best and r > best[0]:
                break
            u, v = round(x+r*dx), round(y+r*dy)
            l, t, h, b = u-22, v-13, u+22, v+13
            if any(l < right and h > left and t < bottom and b > top for left, top, right, bottom in boxes):
                continue
            cost = r + 3 * int(ink[t//2:b//2+1, l//2:h//2+1].sum())
            if best is None or cost < best[0]:
                best = cost, (l, t, h, b), (u, v), (round(x+14*dx), round(y+14*dy))
        if best is None:
            raise ValueError("No free label around " + mark["id"])
        _, box, end, start = best
        boxes.append(box)
        colour = "#004b95" if mark["locality"] and mark["id"] not in {"F165", "F198"} else "#aa204c"
        draw.line([start, end], fill=colour, width=2)
        draw.ellipse((x-14, y-14, x+14, y+14), outline=colour, width=2)
        labels.append((box, end, mark["id"][1:], colour))
    for box, end, label, colour in labels:
        draw.rounded_rectangle(box, radius=4, fill="white", outline=colour, width=2)
        draw.text(end, label, font=face, anchor="mm", fill=colour)
    for j, g in enumerate(grid, 1):
        x, y = round(2*float(g["x_px"])), round(2*float(g["y_px"]))
        tag = str(j) if g["role"] in {"fit", "check"} else g["role"].upper()
        colour = "#007158" if g["role"] != "check" else "#9037a3"
        r = 19 if j <= 12 else 92
        draw.ellipse((x-r, y-r, x+r, y+r), outline=colour, width=4)
        draw.text((x-r-3, y+r), tag, anchor="rt", fill=colour, stroke_width=3, stroke_fill="white", font=font(26))
    return png(plate)


def cards(image, pairs):
    w, h = 736, 226
    sheet = Image.new("RGB", (2*w, ((len(pairs)+1)//2)*h), "white")
    pen = ImageDraw.Draw(sheet)
    title, body = font(17), font(15)
    for j, (m, row) in enumerate(pairs):
        left, top = (j % 2)*w, (j//2)*h
        x, y = float(m["x_px"]), float(m["y_px"])
        patch = image.crop((int(x)-64, int(y)-33, int(x)+64, int(y)+33))
        large = patch.resize((256, 132), Image.Resampling.NEAREST)
        sheet.paste(large, (left+10, top+44))
        sheet.paste(large, (left+276, top+44))
        cx, cy = left+404+2*(x-int(x)), top+110+2*(y-int(y))
        pen.ellipse((cx-15, cy-15, cx+15, cy+15), outline="#b71d46", width=2)
        heading = f"{m['id']}    {m['feature']}    x {x:g}   y {y:g}     " + (row["site"] if row else "no secure ID")
        pen.text((left+12, top+12), heading, font=title, fill="#003f6f")
        result = (row["kind"] or "archived") if row else "unassigned"
        read = row["appendix_rn_c_mm"] if row else ""
        lines = [f"Table  {read or '—'}", f"Fig. 4.14  {m['reread_mm'] or '—'}", "Units  mm", result]
        pen.multiline_text((left+548, top+60), "\n".join(lines), font=body, spacing=10, fill="#223545")
        comment = m["review"] or (row["decision"] if row else "")
        pen.multiline_text((left+10, top+182), textwrap.fill(comment, 76), font=body, fill="#223545")
        pen.rectangle((left, top, left+w-1, top+h-1), outline="#c7d4dd")
    return png(sheet)


def visual_check(image, marks, rows, grid, render):
    if image.size != (3413, 2330):
        raise ValueError("Unexpected Figure 4.14 scan geometry")
    pick = marks[164]
    if image.getpixel((int(float(pick["x_px"])), int(float(pick["y_px"])))):
        raise ValueError("Figure-only thickness no longer registered on a dark mark")
    pairs = list(zip(marks, rows + [None]))
    outputs = {}
    charts = [AUDIT / "numbered.png"]
    index = ["# Rotongaio C station checks", "",
             "[Audit](README.md) · [Numbered plate](numbered.png) · [Unmarked plate and legend](../../sources/taupo-232/smith-fig4-14.png) · [Two readings](../../sources/taupo-232/smith-figure4-14.csv)", "",
             "Each sheet pairs an unmarked nearest-neighbour enlargement with a pointer at the same scale. "
             "Read the three-digit numbers on the full map with prefix F. The caption defines blank dots as absent or indistinguishable. "
             "F198 marks the projected field reference. F199 is a nearby unmatched dot. The plate has no printed station numbers.", "",
             "| Figure ID | Field ID | Table (mm) | Map (mm) | Decision |",
             "| --- | --- | --- | --- | --- |"]
    for start in range(0, len(pairs), 16):
        group = pairs[start:start+16]
        path = AUDIT / f"readings-{start+1:03}-{start+len(group):03}.png"
        charts.append(path)
        if render:
            outputs[path] = cards(image, group)
        for m, r in group:
            site = r["id"] if r else "—"
            table = r["appendix_rn_c_mm"] if r else ""
            decision = (r["kind"] or r["reading"]) if r else "unassigned"
            index.append(f"| [{m['id']}]({path.name}) | {site} | {table or '—'} | {m['reread_mm'] or '—'} | {decision} |")
    if render:
        outputs[AUDIT / "numbered.png"] = numbered_map(image, marks, grid)
    outputs[AUDIT / "plates.json"] = json_bytes(dict(
        source_manifest_sha256=SOURCE_DIGEST,
        plates={p.name: sha256(outputs[p] if render else p.read_bytes()).hexdigest() for p in charts}))
    outputs[AUDIT / "visual-check.md"] = ("\n".join(index) + "\n").encode()
    return outputs


def initial_check(path):
    """Make the numbered plate and reading cards beside a reader's own Fig. 4 scan."""
    image = Image.open(path).convert("L")
    if (image.size != (4300, 6100) or
            sha256(image.tobytes()).hexdigest() != "88ea22314f3f42046579b4dc0672b4f78dc186e949a59600161d05a49a95aced"):
        raise ValueError("Use the native image from Wilson & Walker (1985) p. 206")
    stages = {"T": "Trace without threshold", "A": "Absent without threshold"}
    rows = read_csv(AUDIT / "wilson-1985.csv")
    marks = [dict(id=r["mark"].replace("WW-", "W"), x_px=r["x"], y_px=r["y"],
                  locality=r["reading_cm"] not in stages) for r in rows]
    (path.parent / "ww-numbered.png").write_bytes(numbered_map(image.crop((0, 0, 4300, 3420)), marks, []))
    w, h = 806, 264
    for start in range(0, len(rows), 16):
        group = rows[start:start+16]
        sheet = Image.new("RGB", (2*w, ((len(group)+1)//2)*h), "white")
        pen = ImageDraw.Draw(sheet)
        for j, r in enumerate(group):
            u, v = (j % 2)*w, (j//2)*h
            x, y = float(r["x"]), float(r["y"])
            patch = image.crop((int(x)-96, int(y)-52, int(x)+96, int(y)+52))
            large = patch.resize((384, 208), Image.Resampling.NEAREST)
            sheet.paste(large, (u+10, v+42))
            sheet.paste(large, (u+410, v+42))
            cx, cy = u+602+2*(x-int(x)), v+146+2*(y-int(y))
            pen.ellipse((cx-17, cy-17, cx+17, cy+17), outline="#b71d46", width=2)
            label = f"{r['mark']}    Fig. 4   ({x:g}, {y:g})    cm   {r['reading_cm']} / {r['reread_cm']}"
            decision = stages.get(r["reading_cm"], "Y1 measurement")
            pen.text((u+12, v+12), f"{label}     {decision}", font=font(17), fill="#003f6f")
            pen.rectangle((u, v, u+w-1, v+h-1), outline="#c7d4dd")
        (path.parent / f"ww-{start+1:02}-{start+len(group):02}.png").write_bytes(png(sheet))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--plates", action="store_true", help="Re-render the full plate and all original-pixel reading sheets")
    parser.add_argument("--initial-scan", type=Path, help="Locally annotate Wilson & Walker's page 206 image")
    args = parser.parse_args()
    if args.initial_scan:
        return initial_check(args.initial_scan)
    for path, content in build(args.plates).items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Source replay disagrees with {path}")
        else:
            path.write_bytes(content)


if __name__ == "__main__":
    main()
