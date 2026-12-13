"""Locate the two independently logged D sections and keep their component accounting."""
from hashlib import sha256
from math import ceil, floor
import json

import numpy as np
from PIL import Image, ImageDraw

from benchmarks.european_airfall import SOURCE, accept, hold, read_csv, record
from benchmarks.nz_airfall import font, png
from benchmarks.sakurajima_satsuma import csv_bytes

SRC = SOURCE / "askja-1875"


def point(x, y):
    return complex(x, -y)


def centre(points):
    return complex(np.ptp(points.real)/2 + points.real.min(),
                   np.ptp(points.imag)/2 + points.imag.min())


def register(project):
    params = json.loads((SRC / "sections.json").read_text())
    a, b = params["carey"], params["meara"]
    features = json.loads((SRC / "viti-lakes.geojson").read_bytes())["features"]
    outlines = {f["id"]: project(f["geometry"]["coordinates"][0][0]) for f in features}
    lake, viti = outlines[params["lake_id"]], outlines[params["viti_id"]]
    # Similarity fit to the northern rim, with independent water-body and side checks.
    fit = a["is50v_fit_vertex_x_y"]
    px = np.array([point(x, y) for _, x, y in fit])
    target = np.array([lake[i] for i, _, _ in fit])
    scale, offset = np.linalg.lstsq(np.c_[px, np.ones(len(px))], target, rcond=None)[0]
    # Two centres on the sketch. Northern and eastern squares overlap.
    x0, y0, x1, y1 = b["oskj_bbox_px"]
    centre_px = point((x0+x1)/2, (y0+y1)/2)
    delta = point(*b["viti_px"]) - centre_px
    mscale = (centre(viti)-centre(lake))/delta
    moffset = centre(lake) - mscale*centre_px
    checks = []

    def check(panel, role, label, p, ref, predicted):
        checks.append(dict(panel=panel, role=role, control=label, x=p.real, y=-p.imag,
                           east_m=f"{ref.real:.1f}", north_m=f"{ref.imag:.1f}",
                           residual_m=f"{abs(ref-predicted):.1f}"))

    for role, points in [("fit", fit), ("check", a["check_vertex_x_y"])]:
        for i, x, y in points:
            check("Carey", role, str(i), point(x, y), lake[i], offset + scale*point(x, y))
    p = point(*a["viti_px"])
    check("Carey", "check", "Víti", p, centre(viti), offset+scale*p)
    check("Meara", "fit", "Öskjuvatn", centre_px, centre(lake), moffset+mscale*centre_px)
    check("Meara", "fit", "Víti", centre_px+delta, centre(viti), moffset+mscale*(centre_px+delta))
    # Alternative scales are common changes of registration, not independent errors.
    cpt = point(*a["x1_px"])
    carey_bar = centre(viti)+(cpt-p)*a["bar_m"]/a["bar_width_px"]*scale/abs(scale)
    mpt = point(*b["d_px"])
    m_alt = centre(viti) + (mpt-point(*b["viti_px"]))*np.ptp(lake.real)/(x1-x0)
    return a, b, lake, viti, (scale, offset, carey_bar), (mscale, moffset, m_alt), checks


def sections(rows, project, lonlat):
    a, b, _, _, (scale, offset, bar), (mscale, moffset, alt), checks = register(project)
    records = []

    def add(key, name, position, alternative, raw, citation, panel, pick, second, profile):
        pos = position
        lon, lat = lonlat(pos)
        other = lonlat(alternative)
        row = record(key, name, f"{lon:.9f}", f"{lat:.9f}", raw, "Section log", citation, profile)
        row.update(panel=panel, x_px=pick[0], y_px=pick[1], reread_cm=second, alternative_cm="",
                   review="Source, controls and contact checks in sections/README.md",
                   island_e_m=f"{pos.real:.2f}", island_n_m=f"{pos.imag:.2f}",
                   scale_lon=f"{other[0]:.9f}", scale_lat=f"{other[1]:.9f}")
        records.append(row)
        return row

    top, base, span = a["d_top_px"], a["d_base_px"], a["bar_span_px"]
    lower = floor(100*(base[0]-top[1])/span[1])
    upper = ceil(100*(base[1]-top[0])/span[0])
    y0, y1 = a["repeat_outer_px"]
    row = add("ASK-X1", "X1, peninsula southeast of Víti", offset + scale*point(*a["x1_px"]), bar,
              f"{lower}–{upper}", "Carey et al. (2010) Fig. 2a–b, DOI 10.1007/s00445-009-0317-3. "
              "Carey (2008) p. 177 Fig. 6, peninsula arrow.", "Carey Fig. 6", a["x1_px"],
              f"~{round(100*(y1-y0)/np.diff(a['bar_px'])[0])}",
              "Interpreted from scaled D5 top through D1 base. Includes D2 and D4. Omits UC2 and E–F.")
    accept(row, "interval", lower, "One measured section, map proxy. Allow for contact and bar readings. "
           "Check substitution for nearby Sparks 011 and alternate registration.", upper)
    if not np.isclose(b["d_m"] + b["c1_m"] + b["c2_m"], b["total_m"]):
        raise ValueError("Meara component sum changed")
    cm = round(100*b["d_m"])
    row = add("ASK-0761", "07-61, northeast rim by Víti", moffset + mscale*point(*b["d_px"]), alt,
              str(cm), "Meara (2011) pp. 91–94, Figs. 4.3, 5.15–16 and Table 7.7. Northern D square.",
              "Meara Fig. 4.3", b["d_px"], "290",
              "2.9 m D1–5. Full 5.5 m log includes 1.6 m C2 and 1 m C1. Published GPS inconsistent with lake.")
    accept(row, "measurement", cm, "Explicit D total. Map and named locality agree at rim scale. Test omission and alternative placement.")
    for component in ("B", "C"):
        pick = b[component.lower()+"_px"]
        row = add("ASK-M-"+component, "Meara "+component+" sample locality",
                  moffset + mscale*point(*pick), moffset + mscale*point(*pick), "",
                  "Meara (2011) Fig. 4.3 and pp. 91–94", "Meara Fig. 4.3", pick, "",
                  "Different unit in the three-locality sampling key.")
        hold(row, "", "Not a separate D reading. Do not assign the reference log to the other squares.")
    for r in read_csv(SRC / "other-records.csv"):
        row = record(r["id"], r["site"], "", "", r["raw_cm"], r["source_class"], r["reference"], r["profile"])
        hold(row, "", r["decision"])
        records.append(row)
    rows.extend(records)
    return csv_bytes(list(checks[0]), checks)


def visual_checks(folder, project, render):
    """Preserve source fields beside the numbered map, overlays and original-pixel readings."""
    outputs = {}
    names = ["Carey-map.png", "Meara-map.png", "Carey-log.png", "rim-readings.png"]
    if render:
        a, b, lake, viti, (sc, oc, _), (sm, om, _), _ = register(project)
        base = Image.open(SRC / a["map"]).crop(a["panel_box"]).convert("RGB")
        other = Image.open(SRC / b["map"]).convert("RGB")

        def label(image, x, y, u, v, name, size=16, r=6):
            draw = ImageDraw.Draw(image)
            length = np.hypot(u-x, v-y)
            start = (x+r*(u-x)/length, y+r*(v-y)/length)
            draw.line([start, (u, v)], fill="white", width=5)
            draw.line([start, (u, v)], fill="#96235a", width=2)
            draw.text((u, v), name, anchor="mm", font=font(size), fill="#88204b",
                      stroke_fill="white", stroke_width=3)

        def outline(image, vertices, s, o, width):
            px = (vertices-o)/s
            ImageDraw.Draw(image).line([(z.real, -z.imag) for z in px], fill="#26baba", width=width)

        plate = base.copy()
        for vertices in (lake, viti):
            outline(plate, vertices, sc, oc, 3)
        label(plate, *a["x1_px"], 968, 275, "1   X1", 27, 9)
        outputs[folder/names[0]] = png(plate)
        plate = other.copy()
        label(plate, *b["d_px"], 287, 543, "1   D", 14)
        label(plate, *b["c_px"], 290, 598, "2   C", 14)
        label(plate, *b["b_px"], 154, 612, "3   B", 14)
        outputs[folder/names[1]] = png(plate)
        plate = Image.open(SRC / a["figure"]).convert("RGB")
        card = Image.new("RGB", (1200, 544), "white")
        draw = ImageDraw.Draw(card)
        crop = plate.crop((342, 7, 556, 169)).resize((642, 486), Image.Resampling.NEAREST)
        card.paste(crop, (10, 48))
        draw.text((12, 11), "1    ASK-X1     |     Carey et al. Fig. 2b     |     3× native pixels", font=font(21), fill="#15365a")
        for name, y in zip(("D5 top", "D5 / D4", "D4 / D3", "D3 / D2", "D2 / D1", "D1 base"),
                           a["contacts_d5_to_d1_px"], strict=True):
            level = 48+3*(y-7)
            draw.line([(648, level), (724, level)], fill="#a22052", width=2)
            draw.text((737, level), f"{name}    y = {y:g} px", anchor="lm", font=font(18), fill="#662341")
        draw.text((700, 480), "1 m bar     y = 78.5 to 144 px", font=font(19), fill="#15365a")
        outputs[folder/names[2]] = png(card)
        sheet = Image.new("RGB", (1160, 820), "#f7fafc")
        draw = ImageDraw.Draw(sheet)
        for i, (image, square, factor, s, o, title) in enumerate([
            (base, (700, 306, 874, 434), 3, sc, oc, "Carey   •   1  X1     (782, 410)     3×"),
            (other, (179, 556, 249, 603), 8, sm, om, "Meara   •   1  D     2  C     3  B     8×"),
        ]):
            top = 408*i
            draw.text((13, top+2), title, font=font(17), fill="#15365a")
            x0, y0, x1, y1 = square
            crop = image.crop(square).resize(((x1-x0)*factor, (y1-y0)*factor), Image.Resampling.NEAREST)
            sheet.paste(crop, (10, top+24))
            for vertices in (lake, viti):
                outline(crop, vertices, s/factor, o+s*point(x0, y0), 3)
            if i == 0:
                label(crop, 246, 312, 403, 174, "1    X1", 20, 11)
            else:
                for key, name, dest in (("d_px", "1   D", (488, 65)), ("c_px", "2   C", (510, 283)),
                                        ("b_px", "3   B", (167, 340))):
                    x, y = b[key]
                    label(crop, factor*(x-x0), factor*(y-y0), *dest, name, 18, 9)
            sheet.paste(crop, (588, top+24))
        outputs[folder/names[3]] = png(sheet)
    outputs[folder/"checksums.json"] = (json.dumps({
        p.name: sha256(outputs[p] if render else p.read_bytes()).hexdigest()
        for p in (folder/name for name in names)}, indent=2)+"\n").encode()
    return outputs
