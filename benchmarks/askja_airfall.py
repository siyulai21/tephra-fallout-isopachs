"""Rebuild the Askja 1875 layer D survey and the separate Figure 10b evidence for C."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import degrees
import textwrap

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer

from benchmarks.askja_sections import preserve_pixels, sections, visual_checks
from benchmarks.european_airfall import ROOT, SOURCE, accept, hold, json_bytes, read_csv, record
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.nz_airfall import font, numbered_map, png
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks.source_fixtures import PLATES, plate_links
from src.empirical_isopach.visualization.shorelines import geometry

SLUG = "askja-1875"
STEM = f"{SLUG}-sparks-layer-d"
SRC = SOURCE / SLUG
AUDIT = ROOT / "data/audits" / SLUG
LAYER_C = AUDIT / "layer-c"
DEFINITION = "Askja, 29 March 1875. Compacted bulk thickness of the Plinian pumice fall, layer D in Iceland."
SOURCE_DIGEST = "a49763a082f2d92328b9553ab8714e9eb7209fcb5b45ce71850bb0efac06e17e"
ISN = Transformer.from_crs(4326, 3057, always_xy=True)


def verify_sources():
    signed = (SRC / "SHA256SUMS").read_bytes()
    if sha256(signed).hexdigest() != SOURCE_DIGEST:
        raise ValueError("Changed Askja source inventory")
    for entry in signed.decode().splitlines():
        digest, name = entry.split("  ")
        if sha256((SRC / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed source for Askja: {name}")


def pixel(p):
    # Positive imaginary component points UP in the native 1240 x 1683 scan.
    return complex(float(p["x_px"]), -float(p["y_px"]))


def project(vertices):
    east, north = ISN.transform(*np.array(vertices).T)
    return east + 1j*north


def lonlat(p):
    return ISN.transform(p.real, p.imag, direction="INVERSE")


def registration(control_file=SRC / "controls.csv"):
    # Each map shows the same lake. A single orientation ties the three
    # diagrams together. Only the regional map also resolves the east coast.
    lake = project(json.loads((SRC / "oskjuhydrology.geojson").read_bytes())["geometry"]["coordinates"][0][0])
    centre = complex((lake.real.min()+lake.real.max())/2, (lake.imag.min()+lake.imag.max())/2)
    coastline = max(geometry("f/16/15/1").geoms, key=lambda g: g.area)
    vertices = np.asarray(coastline.exterior.coords)
    controls = read_csv(control_file)
    origins, bars = {}, {}
    for panel in ("proximal", "medial", "regional"):
        group = [c for c in controls if c["panel"] == panel]
        a, b = [pixel(c) for c in group if c["role"] == "anchor"]
        origins[panel] = (a + b)/2
        left, right = [c for c in group if c["role"] == "scale"]
        bars[panel] = float(right["span_m"])/abs(pixel(right) - pixel(left))
    ties = [c for c in controls if c["gshhg_index"]]
    for c in ties:
        official = vertices[int(c["gshhg_index"])]
        if np.max(abs(official - [float(c["longitude"]), float(c["latitude"])])) > 1e-7:
            raise ValueError("Wrong GSHHG tie " + c["feature"])
    z = np.array([pixel(c) - origins["regional"] for c in ties])
    w = project(vertices[[int(c["gshhg_index"]) for c in ties]]) - centre
    fit = np.array([c["role"] == "fit" for c in ties])
    # Complex slope constrained to pass through the lake. No shear.
    slope = np.vdot(z[fit], w[fit])/np.vdot(z[fit], z[fit])
    unit = slope/abs(slope)
    factors = {k: v*unit for k, v in bars.items()}
    factors["regional"] = slope
    alternate = bars["regional"]*unit
    for c, pred, actual in zip(ties, z*slope, w, strict=True):
        c["error_m"] = f"{abs(pred-actual):.1f}"
        c["projected_x_px"] = f"{(origins['regional']+actual/slope).real:.2f}"
        c["projected_y_px"] = f"{-(origins['regional']+actual/slope).imag:.2f}"
    # BLAS reductions vary in the last bits across CPUs. Round the receipt
    # below micrometre precision across the scan, retaining full precision
    # for site coordinates and residuals.
    receipt = dict(
        lake_e_m=round(centre.real, 7), lake_n_m=round(centre.imag, 7),
        angle_degrees=round(degrees(np.angle(unit)), 10),
        panels={
            k: dict(origin_x_px=origins[k].real, origin_y_px=-origins[k].imag,
                    bar_m_per_pixel=round(bars[k], 10), fitted_m_per_pixel=round(abs(factor), 10),
                    east_coefficient=round(factor.real, 10), north_coefficient=round(factor.imag, 10))
            for k, factor in factors.items()
        },
    )

    def locate(p, printed_scale=False):
        panel = p["panel"]
        factor = alternate if panel == "regional" and printed_scale else factors[panel]
        return centre + factor*(pixel(p)-origins[panel])

    vent = next(c for c in controls if c["role"] == "vent")
    return locate, lonlat(locate(vent)), receipt, controls, ties, lake, project(vertices)


def stations(marks, locate, image):
    if image.size != (1240, 1683):
        raise ValueError("Unexpected Figure 10 scan")
    grey = image.convert("L")
    rows = []
    for j, m in enumerate(marks, 1):
        key = m["id"]
        panel, raw, second = m["panel"], m["first_cm"], m["reread_cm"]
        if key != f"ASK-D-{j:03}" or panel != ("proximal" if j <= 25 else "medial" if j <= 68 else "regional"):
            raise ValueError(f"Review the position or order of {key}")
        p = pixel(m)
        if grey.getpixel((int(p.real), int(-p.imag))) >= 120:
            raise ValueError(f"Printed mark missing at {key}")
        if raw != second.rstrip("?") or (second.endswith("?") != (j in (9, 10))):
            raise ValueError("Unreviewed rereading for " + key)
        position = locate(m)
        lon, lat = lonlat(position)
        altlon, altlat = lonlat(locate(m, printed_scale=True))
        reference = (f"Sparks, Wilson & Sigurdsson (1981), p. 250 fig. 10a {panel}, "
                     f"layer D, {key}. https://doi.org/10.1098/rsta.1981.0023")
        row = record(key, f"Layer D {panel} {j:03}", f"{lon:.9f}", f"{lat:.9f}",
                     raw, "Mapped field dot, layer D", reference)
        row.update(panel=panel, x_px=m["x_px"], y_px=m["y_px"], reread_cm=second,
                   alternative_cm=m["alternative_cm"], review=m["review"],
                   island_e_m=f"{position.real:.2f}", island_n_m=f"{position.imag:.2f}",
                   scale_lon=f"{altlon:.9f}", scale_lat=f"{altlat:.9f}")
        if j in (9, 10):
            hold(row, "unclear_thickness", "Paired labels 180 and 35 could be interchanged at 009 and 010. "
                 "Archive both dots and test both permutations.")
        elif j == 8 and raw == ">216":
            accept(row, "lower_limit", "216", "Leading > retained. Fit the reported minimum at 216 cm.")
        else:
            if not float(raw) > 0:
                raise ValueError("Invalid thickness at " + key)
            accept(row, "measurement", raw, "Positive local thickness of the compacted layer in cm.")
        rows.append(row)
    if Counter(r["kind"] for r in rows) != {"measurement": 133, "lower_limit": 1, "": 2}:
        raise ValueError("Layer D inventory changed")
    return rows


def c_stations(locate, image):
    """Read C independently of D. The two panels do not identify common exposures."""
    grey = image.convert("L")
    survey = []
    for j, mark in enumerate(read_csv(LAYER_C / "sparks-figure-10b.csv"), 1):
        key = mark["id"]
        panel = mark["panel"]
        cm = mark["first_cm"]
        p = pixel(mark)
        if (key != f"ASK-C-{j:03}" or panel != ("proximal" if j <= 19 else "medial" if j <= 63 else "regional")
                or grey.getpixel((int(p.real), int(-p.imag))) >= 120 or not float(cm) > 0
                or mark["reread_cm"] != cm + ("?" if j == 71 else "")):
            raise ValueError("Check Fig. 10b mark and reread at " + key)
        position = locate(mark)
        lon, lat = lonlat(position)
        altlon, altlat = lonlat(locate(mark, printed_scale=True))
        ref = (f"Sparks, Wilson & Sigurdsson (1981), p. 250 fig. 10b {panel}, layer C, "
               f"{key}. https://doi.org/10.1098/rsta.1981.0023")
        row = record(key, f"Layer C {panel} {j:03}", f"{lon:.9f}", f"{lat:.9f}",
                     cm, "Mapped field dot, layer C", ref)
        row.update(mark, island_e_m=f"{position.real:.2f}", island_n_m=f"{position.imag:.2f}",
                   scale_lon=f"{altlon:.9f}", scale_lat=f"{altlat:.9f}")
        if panel == "proximal" or j == 51:
            hold(row, "unresolved_facies", "At the lake or near its east rim. C1 cannot be isolated from C2 currents.")
        elif j == 71:
            hold(row, "unclear_thickness", "One dot between 9 and 1.9. Test both assignments.")
        else:
            accept(row, "measurement", cm, "Downwind C fall in cm. May include airborne co-surge ash.")
        survey.append(row)
    if Counter(r["reading"] for r in survey) != {"": 66, "unresolved_facies": 20, "unclear_thickness": 1}:
        raise ValueError("Layer C inventory changed")
    return survey


def build(plates=False):
    verify_sources()
    locate, vent, receipt, controls, ties, lake, coast = registration()
    marks = read_csv(SRC / "sparks-figure-10a.csv")
    source = Image.open(SRC / "sparks-figure-10.png")
    rows = stations(marks, locate, source)
    plate_rows = rows.copy()
    section_controls = sections(rows, project, lonlat)
    # Match the reported coordinate precision across projection libraries.
    vent = tuple(round(float(v), 9) for v in vent)
    data = ROOT / "data/replay"
    files = publication_files(SLUG, vent, DEFINITION, rows, data / f"{STEM}-reported.csv", data / f"{STEM}-fitting.csv")
    files[AUDIT / "registration.json"] = json_bytes(receipt)
    files[AUDIT / "coastal-checks.csv"] = csv_bytes(list(ties[0]), ties)
    files[AUDIT / "sections" / "controls.csv"] = section_controls
    files.update(visual_checks(AUDIT / "sections", project, plates))
    files.update(visual_review(source, plate_rows, receipt, controls, lake, coast, plates))
    locate, _, receipt, controls, ties, lake, coast = registration(LAYER_C / "controls.csv")
    survey = c_stations(locate, source)
    files[LAYER_C / "registration.json"] = json_bytes(receipt)
    files[LAYER_C / "coastal-checks.csv"] = csv_bytes(list(ties[0]), ties)
    files[LAYER_C / "localities.csv"] = csv_bytes(list(survey[0]), survey)
    files.update(visual_review(source, survey, receipt, controls, lake, coast, plates, layer="C"))
    return files


def cards(image, rows, figure):
    width, height = 792, 246
    sheet = Image.new("RGB", (2*width, ((len(rows)+1)//2)*height), "white")
    draw = ImageDraw.Draw(sheet)
    title, body = font(17), font(15)
    for j, row in enumerate(rows):
        left, top = (j % 2)*width, (j//2)*height
        x, y = float(row["x_px"]), float(row["y_px"])
        original = image.crop((int(x)-46, int(y)-24, int(x)+46, int(y)+24))
        large = original.resize((276, 144), Image.Resampling.NEAREST)
        sheet.paste(large, (left+12, top+40))
        sheet.paste(large, (left+300, top+40))
        cx, cy = left+438+3*(x-int(x)), top+112+3*(y-int(y))
        draw.ellipse((cx-12, cy-12, cx+12, cy+12), outline="#b71d46", width=2)
        heading = f"{row['id']}     Fig. {figure}   {row['panel']}     field dot     x {x:g}   y {y:g}"
        draw.text((left+12, top+10), heading, font=title, fill="#003f6f")
        result = {"measurement": "Measurement", "lower_limit": "Minimum", "": "Archived"}[row["kind"]]
        lines = [f"First  {row['source_value_cm']} cm", f"Check  {row['reread_cm']} cm", result,
                 f"{row['value_cm']} cm" if row["kind"] else
                 f"Also  {row['alternative_cm']} cm" if row["alternative_cm"] else "Facies unresolved"]
        draw.multiline_text((left+592, top+54), "\n".join(lines), font=body, spacing=10, fill="#223545")
        note = row["review"] or row["decision"]
        draw.multiline_text((left+12, top+194), textwrap.fill(note, 80), font=body, fill="#223545")
        draw.rectangle((left, top, left+width-1, top+height-1), outline="#c7d4dd")
    return png(sheet)


def control_overlay(source, rows, receipt, controls, lake, coast, top):
    plate = source.crop((0, top, 1240, top+710)).resize((3720, 2130), Image.Resampling.NEAREST).convert("RGB")
    pen = ImageDraw.Draw(plate)
    centre = complex(receipt["lake_e_m"], receipt["lake_n_m"])

    def xy(p):
        return round(3*p.real), round(-3*(p.imag + top))

    for panel, data in receipt["panels"].items():
        origin = complex(data["origin_x_px"], -data["origin_y_px"])
        slope = complex(data["east_coefficient"], data["north_coefficient"])

        def overlay(point):
            return xy(origin + (point-centre)/slope)

        pen.line([overlay(p) for p in lake], fill="#006e64", width=3)
        if panel == "regional":
            pen.line([overlay(p) for p in coast], fill="#006e64", width=3)
        for row in rows:
            if row["panel"] == panel:
                east, north = ISN.transform(float(row["longitude"]), float(row["latitude"]))
                u, v = overlay(complex(east, north))
                pen.ellipse((u-11,v-11,u+11,v+11), outline="#0055af" if row["kind"] else "#af1d52", width=2)
        pen.ellipse((xy(origin)[0]-10, xy(origin)[1]-10, xy(origin)[0]+10, xy(origin)[1]+10), outline="#006e64", width=4)
    for c in controls:
        u, v = xy(pixel(c))
        if c["role"] in {"scale", "anchor"}:
            pen.rectangle((u-8, v-8, u+8, v+8), outline="#bf5700", width=3)
        elif c["role"] == "vent":
            pen.ellipse((u-66, v-66, u+66, v+66), outline="#bf5700", width=4)
        else:
            colour = "#8230ae" if c["role"] == "check" else "#a1300b"
            end = xy(complex(float(c["projected_x_px"]), -float(c["projected_y_px"])))
            pen.line([(u, v), end], fill=colour, width=3)
            pen.ellipse((u-13, v-13, u+13, v+13), outline=colour, width=3)
            pen.text((u+16, v+16), c["feature"][-1], font=font(28), stroke_fill="white",
                     fill=colour, stroke_width=3)
    return png(plate)


def visual_review(image, rows, receipt, controls, lake, coast, render, layer="D"):
    if layer == "C":
        folder, figure, top, crop_y = LAYER_C, "10b", 790, 790
        links = ("[Decisions](../PHASES.md) · [Full page and caption](../../../sources/askja-1875/sparks-figure-10.png) · "
                 "[Numbered panel](numbered.png) · [Registration](controls.png) · "
                 "[Transcript](sparks-figure-10b.csv) · [Ledger](localities.csv)")
        legend = ("Blue rings mark accepted dots and red rings mark exclusions. The numbers use prefix ASK-C-. "
                  "The fourfold copy shows the whole lower panel, y = 790–1499. Cards and 100 px grid squares "
                  "use the uncropped scan with A1 at upper left. Click an ID for the original and marked views.")
    else:
        folder, figure, top, crop_y = AUDIT, "10a", 100, 0
        directory = "../../sources/askja-1875/"
        links = (f"[Audit](README.md) · [Original and caption]({directory}sparks-figure-10.png) · "
                 "[Numbered map](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) · [Coordinate check](controls.png) · "
                 f"[Transcript]({directory}sparks-figure-10a.csv) · [Ledger](localities.csv)")
        legend = ("The numbers use prefix ASK-D-. Blue rings mark fitted observations and red rings mark "
                  "two dots with competing readings. The fourfold plate keeps both panels for context. "
                  "Only panel a reports layer D. Click an ID for two threefold enlargements, with and without "
                  "a pointer. Each uses the original pixels. The grid references use 100 × 100 pixel cells "
                  "from the upper left of the native scan. A1 starts at (0, 0).")
    index = [f"# Askja layer {layer} field dots", "", links, "", legend, "",
             "| ID | Panel | Grid | First (cm) | Reread (cm) | Decision |",
             "| --- | --- | --- | --- | --- | --- |"]
    outputs = {}
    paths = [folder / "numbered.png", folder / "controls.png"]
    if render:
        panel = image.crop((0, crop_y, 1240, crop_y+710)) if crop_y else image
        marks = [dict(x_px=2*float(r["x_px"]), y_px=2*(float(r["y_px"])-crop_y),
                      id=layer+r["id"][-3:], locality=r["kind"]) for r in rows]
        larger = panel.resize((panel.width*2, panel.height*2), Image.Resampling.NEAREST)
        outputs[paths[0]] = numbered_map(larger, marks, [])
        outputs[paths[1]] = control_overlay(image, rows, receipt, controls, lake, coast, top)
    for start in range(0, len(rows), 16):
        part = rows[start:start+16]
        path = folder / f"readings-{start+1:03}-{start+len(part):03}.png"
        paths.append(path)
        if render:
            outputs[path] = cards(image, part, figure)
        for r in part:
            grid = chr(65+int(float(r["x_px"])//100)) + str(1+int(float(r["y_px"])//100))
            decision = r["kind"] or "archived"
            index.append(f"| [{r['id']}]({path.name}) | {r['panel']} | {grid} | "
                         f"{r['source_value_cm']} | {r['reread_cm']} | {decision} |")
    if render:
        preserve_pixels(outputs)
    archived_plates = {
        "numbered.png": "2081772a0b69640191adba2da39e97b87769196ba8cec8476b8f31266b8da293",
    }
    plate_hashes = {}
    for p in paths:
        if render:
            plate_hashes[p.name] = sha256(outputs[p]).hexdigest()
        elif p.is_file():
            plate_hashes[p.name] = sha256(p.read_bytes()).hexdigest()
        else:
            print(f"{p.name}: absent locally (archived in v0-data-sources-archive); bytes not verified live.")
            plate_hashes[p.name] = (PLATES.get(p.relative_to(ROOT).as_posix()) or archived_plates[p.name])
    outputs[folder / "plates.json"] = json_bytes(dict(
        source_manifest_sha256=SOURCE_DIGEST,
        plates=plate_hashes))
    outputs[folder / "visual-check.md"] = plate_links(folder, "\n".join(index)+"\n").encode()
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--plates", action="store_true", help="Regenerate the source and coordinate overlays and reading sheets")
    args = parser.parse_args()
    for path, content in build(args.plates).items():
        if args.verify:
            if path.read_bytes() != content:
                raise ValueError(f"Source replay disagrees with {path}")
        else:
            path.write_bytes(content)


if __name__ == "__main__":
    main()
