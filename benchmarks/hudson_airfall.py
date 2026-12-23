"""Replay the 12–15 August 1991 Cerro Hudson fallout survey."""
import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from statistics import mean

from pyproj import Transformer

from benchmarks.european_airfall import ROOT, SOURCE, accept, hold, json_bytes, read_csv, record
from benchmarks import hudson_argentina
from benchmarks.japanese_caldera_airfall import GEOD, publication_files
from benchmarks.sakurajima_satsuma import csv_bytes

SLUG = "hudson-1991"
STEM = "hudson-1991-phase-ii"
VENT = (-72.97, -45.90)
DEFINITION = ("Cerro Hudson, Chile, 12–15 August 1991. Combined phase II airborne fallout "
              "in the southeast sector, including preserved terrestrial and lake beds.")
DATA = SOURCE / SLUG
AUDIT = ROOT / "data/audits" / SLUG
GPS = {"LLP": "Laguna de los Patos", "LM": "Laguna Magdalena", "LS": "Laguna Serena",
       "CCL1": "Laguna sin Nombre", "CCL2": "Laguna de los Flamencos", "CCL3": "Laguna de los Pescados"}
MIXED = {
    "LLP_G01": "High soil content", "LLP_G02": "Same field description as LLP_G01",
    "LLP_G05": "Indistinct layer mixed with fine sediment",
    "LM_G01": "Layer described as nearly identical to LLP_G01–03, with uncertain soil fraction",
    "LM_G02": "Indistinct, possible soil mixing", "LM_G03": "Mixed with other sediment",
    "LM_G05": "Coarse tephra mixed with soil", "LM_G06": "Layer similar to LM_G05",
    "LM01a": "Possible sediment mixing, 23.6% organic and dry density 0.15 g/cm³",
    "LM02": "Similar to LM01a, 8% organic and dry density 0.16 g/cm³",
}


def degrees(raw):
    """Convert the signed DMS in the field and lake registers."""
    if raw == "n/a":
        return ""
    d, m, s = map(int, raw.split(":"))
    if d >= 0 or not 0 <= m < 60 or not 0 <= s < 60:
        raise ValueError(raw)
    return f"{d - m/60 - s/3600:.7f}"


def cm(mm):
    return format((Decimal(mm) / 10).normalize(), "f")


def gps_stations(rows):
    checks = {a["code"]: a for a in read_csv(DATA / "Streeter-T2.csv")}
    for lake, name in enumerate(("terrestrial_measurements.csv", "lake_core_measurements.csv")):
        for line, r in enumerate(read_csv(DATA / name), 2):
            code = r["Core_ID" if lake else "Sample_ID"]
            if not code:
                if any(r.values()):
                    raise ValueError("Unlabelled nonempty row")
                continue
            catchment = next(k for k in GPS if code.startswith(k))
            observed = [r[f"Thickness {'' if lake else 'measurement '}{j} (mm)"] for j in range(1, 5)]
            reported = r["Mean thickness (mm)" if lake else "Mean_T (mm)"]
            readings = [Decimal(t) for t in observed if t != "NA"]
            mm = mean(readings).quantize(Decimal(1), rounding=ROUND_HALF_UP) if readings else None
            check = checks.pop(code, None)
            if check and check["mm"] != ("NA" if mm is None else str(mm)):
                raise ValueError(f"Article and field sheet disagree at {code}")
            profile = (f"Water depth {r['Depth of lake at core location']} m" if lake else r["Veg_type"])
            profile += f". Measurements in mm {' / '.join(observed)}. Reported mean {reported} mm. " + r["Notes"]
            ref = f"Lawson et al. (2024), {name} row {line}, {code}"
            if check:
                ref += f" + Streeter et al. (2024), Table 2 {check['core']}"
            row = record("H91-" + ("C-" if lake else "T-") + code, f"{GPS[catchment]} {code}",
                         r["E"], r["N"], "" if reported == "NA" else cm(reported),
                         "2020 lake core" if lake else "2020 land section", ref, profile.strip())
            if code == "CCL3_G02":
                hold(row, "unclear_thickness", "Field team marked DISCARD for probable disturbance.")
            elif code in MIXED:
                hold(row, "unclear_thickness", MIXED[code] + ". No separate fallout thickness established.")
            elif mm is None:
                hold(row, "occurrence_only", "Tephra sampled without thickness or a local thickness conversion.")
            elif mm == 0:
                hold(row, "unresolved_horizon", f"No layer in this drive. Nearby {code}a recovered a bed. "
                     "No secure recovery of the 1991 horizon or local detection threshold.")
            elif code == "CCL1_01":
                accept(row, "measurement", cm(mm), "Single extruded bed measurement confirmed by Table 2.")
            else:
                reason = f"One preserved 1991 bed. Mean of {len(readings)} readings, nearest mm."
                if str(mm) != reported:
                    if code not in {"CCL2_G01", "LM04"}:
                        raise ValueError(f"Check the field mean at {code}")
                    reason += f" Raw readings give {mm} mm in place of the inconsistent {reported} mm field mean."
                if code in ("CCL1_S01", "CCL1_S02", "CCL1_S03"):
                    reason += " Basal subunit included once within measured bed."
                accept(row, "measurement", cm(mm), reason)
            rows.append(row)
    if checks:
        raise ValueError("Unmatched lake identifiers")


def profiles(rows):
    picks = {p["Locale"]: p for p in read_csv(DATA / "Kratzmann-F10.csv")}
    calibration = []
    for r in read_csv(DATA / "Kratzmann-locations.csv"):
        key = r["Locale"]
        lon = "" if key == "L-1" else degrees(r["Longitude"])
        label = f"Kratzmann (2009), Appendix A {key}"
        if key.isnumeric():
            label += " + Table 1.S1"
        row = record(f"H91-K{key}", f"Kratzmann {key}", lon, degrees(r["Latitude"]), "",
                     "2006 register" if "-" in key else "2005 register", label,
                     f"{r['Date']}, {r['Eruption']}. Samples {r['Samples collected']}.")
        if key in picks:
            if r["Table 1.S1 phase"] != "1991-P2":
                raise ValueError(key)
            p = picks.pop(key)
            value = (float(p["base_y"]) - float(p["top_y"])) * 80 / (1226-149)
            check = (float(p["thesis_base_y"]) - float(p["thesis_top_y"])) * 80 / (2000-727)
            if abs(value-check) > 0.6:
                raise ValueError("Check the section contacts for " + key)
            rounded = f"{round(2*value)/2:g}"
            calibration.append(dict(id=row["id"], Fig10_cm=f"{value:.3f}", Fig310_cm=f"{check:.3f}", adopted_cm=rounded))
            row.update(source_value_cm=rounded, source_class="graphical section total",
                       reference=label + f" + Kratzmann et al. (2010), Fig. 10 L{key}")
            accept(row, "measurement", rounded, "Full phase II column from local base to uppermost contact. "
                   "Read to half a centimetre and checked against thesis Fig. 3.10.")
        elif key == "L-1":
            hold(row, "", "Longitude contains 75 seconds. No unique correction or local thickness.")
        elif key == "4":
            hold(row, "", "Phase I only, outside 12–15 August.")
        elif r["Table 1.S1 phase"] == "1991-P2":
            hold(row, "occurrence_only", "Phase II listed. No tied column or total in the published register.")
        elif "1991" in r["Eruption"]:
            hold(row, "attribution_uncertain", "1991 listed. No phase or total tabulated for this 2006 station.")
        else:
            hold(row, "", "Other or unassigned eruption in the register. No 1991 absence inferred.")
        rows.append(row)
    if picks:
        raise ValueError("Missing section locations")
    return calibration


def radio(rows):
    for p in read_csv(DATA / "Naranjo-T2.csv"):
        key = p["ID"]
        ref = "Naranjo et al. (1993), Table 2 p. 22"
        place = ("Wikidata " + p["camp Wikidata"]) if p["camp Wikidata"] else ("GeoNames " + p["GeoNames"])
        value = p["Espesor (cm)"].replace(",", ".")
        row = record(key, p["Localidad"], p["camp lon"] or p["lon"], p["camp lat"] or p["lat"],
                     value, "1991 radio report", ref + ", " + place,
                     "Preliminary local thickness for 12–15 August. Approximate named locality.")
        if key == "H91-N01":
            hold(row, "", "Possible overlap with H91-B06. Preserve the 12 cm radio report separately "
                 "and prefer the field survey's plotted 9 cm site.", "H91-B06")
        else:
            accept(row, "measurement", value, "Town or settlement as positional proxy, no sampling address given.")
        rows.append(row)


def registration(rows):
    """Similarity with scale, rotation and translation in WGS84 / UTM 18S."""
    project = Transformer.from_crs(4326, 32718, always_xy=True)
    gps = [r for r in rows if r["id"].startswith(("H91-T-", "H91-C-"))]
    controls = read_csv(DATA / "Streeter-controls.csv")

    def point(p):
        return complex(float(p["x"]), -float(p["y"]))

    def centre(south):
        xs, ys = zip(*(project.transform(float(r["longitude"]), float(r["latitude"])) for r in gps
                       if ("CCL" in r["id"]) == south))
        return complex((min(xs)+max(xs))/2, (min(ys)+max(ys))/2)

    north, south = centre(False), centre(True)
    nw, se = map(point, controls[:2])
    coefficient = (south - north)/(se - nw)
    offset = north - coefficient*nw

    def locate(p):
        xy = offset + coefficient*point(p)
        return project.transform(xy.real, xy.imag, direction="INVERSE")

    locations = {r["id"]: r for r in rows}
    for p in controls:
        lon, lat = locate(p)
        p.update(lon=f"{lon:.6f}", lat=f"{lat:.6f}", error_m="")
        if p["role"] in locations:
            r = locations[p["role"]]
            error = GEOD.inv(lon, lat, float(r["longitude"]), float(r["latitude"]))[2]
            p.update(error_m=f"{error:.1f}")
    # Register to the two town symbols independently as a sensitivity check.
    def town(p):
        r = locations[p["role"]]
        return complex(*project.transform(float(r["longitude"]), float(r["latitude"])))

    a, b = controls[2:4]
    alt_factor = (town(b) - town(a)) / (point(b) - point(a))
    alternate = []
    for p in read_csv(DATA / "Streeter-F1b.csv"):
        key, label = p["ID"], p["label_cm"]
        if label != p["second_reading_cm"]:
            raise ValueError(key)
        lon, lat = locate(p)
        row = record(key, p["location"], f"{lon:.5f}", f"{lat:.5f}", label,
                     "1991 mapped survey", "Banks and Iven (1991) via Streeter et al. (2024), Fig. 1B " + key,
                     f"White circle at ({p['x']}, {p['y']}) px. Label in cm.")
        if label.endswith("?"):
            hold(row, "unclear_thickness", "Two overlapping markers share one 1.5 cm label. Assignment uncertain.")
        else:
            xy = town(a) + (point(p) - point(a)) * alt_factor
            xx, yy = project.transform(xy.real, xy.imag, direction="INVERSE")
            alternate.append(dict(id=key, Lon=f"{xx:.5f}", Lat=f"{yy:.5f}"))
            accept(row, "measurement", label, "Printed field reading. Position from mapped marker.")
        rows.append(row)
    scale = abs(point(controls[-1])-point(controls[-2]))
    transform = dict(crs="EPSG:32718", metres_per_pixel=round(abs(coefficient), 5),
                     factor_real_imag=[round(coefficient.real, 8), round(coefficient.imag, 8)],
                     offset_east_north_m=[round(offset.real, 4), round(offset.imag, 4)],
                     bar_length_m=round(abs(coefficient)*scale, 2))
    return transform, controls, alternate


def supplementary(rows):
    for r in read_csv(DATA / "related-reports.csv"):
        row = record(r["id"], r["site"], r["longitude"], r["latitude"], r["raw_cm"],
                     "Contemporaneous report", r["reference"], r["profile"])
        hold(row, r["reading"], r["decision"], r["linked"])
        rows.append(row)
    for r in read_csv(DATA / "Wilson-T2.csv"):
        key = r["row"]
        row = record("H91-W" + key, f"Roof account {key}", "", "", r["Naranjo_ash_cm"],
                     "Roof interview", f"Wilson et al. (2012), Table 2 row {key}",
                     f"{r['distance_km']} km. Farmer estimate {r['ash_and_snow_estimate_cm']} cm ash and snow.")
        hold(row, "", "No fixed position. Comparison column attributed to Naranjo. "
             "Combined snow depth supplies no separate ash thickness.")
        rows.append(row)
    for r in read_csv(DATA / "Fagel-E1.csv"):
        name = r["core"] + " " + r["event"]
        value = Decimal(r["base_cm"])-Decimal(r["top_cm"])
        row = record("H91-" + name.replace(" ", "-"), "Lake Jeinimeni " + name,
                     degrees(r["longitude"]), degrees(r["latitude"]), str(value), "2014 lake core",
                     "Fagel et al. (2021), §3.1 and Figs. 2–4 " + name,
                     f"{r['top_cm']}–{r['base_cm']} cm below sediment surface. Assigned {r['year']}.")
        if r["year"] == "1991":
            accept(row, "measurement", value, "Bed thickness from both logged contacts. Lead and caesium age range and glass chemistry support 1991.")
        else:
            hold(row, "", "Older 1971 event in the same hole.")
        rows.append(row)
    for r in read_csv(DATA / "Craig-B2.csv"):
        key = r["ID"]
        row = record("H91-F" + key, f"{r['Location']} farm {key}", "", "", cm(r["Actual Thickness mm"]),
                     "2008 interview", f"Craig (2015), Appendix B Table B.2 ID {key}",
                     f"{r['Distance to vent km']} km. Farmer {r['Farmer Thickness mm']} mm. "
                     f"Actual {r['Actual Thickness mm']} mm.")
        hold(row, "", "No farm coordinates or uniquely matched sections. Distance and district do not locate a station.")
        rows.append(row)


def sample_links(rows):
    stations = {r["id"][6:]: r for r in rows if r["id"].startswith(("H91-C-", "H91-T-"))}
    links = []
    for name in ("GSDnorth.csv", "GSDsouth.csv"):
        groups = Counter(q["sample"] for q in read_csv(DATA / name))
        for code, n in groups.items():
            row = stations[code.replace(" ", "")]
            links.append(dict(source=name, name=code, bins=n, evidence=row["id"], fitted=row["accepted_id"]))
    return links


def support(rows):
    """Separate reach of known occurrences from numerical support for each level."""
    def coordinates(r):
        return float(r["longitude"]), float(r["latitude"])

    def campaign(r):
        prefix = r["id"][4]
        if r["id"].startswith("H91-CV"):
            return "soil"
        return "2020" if prefix in ("T", "C", "S") else prefix

    sites = [r for r in rows if r["kind"]]
    probes = [r for r in rows if r["reading"] and not r["accepted_id"] and r["longitude"] and r["latitude"]]
    v = {r["id"]: GEOD.inv(*VENT, *coordinates(r)) for r in sites + probes}

    def position(r):
        azimuth, _, metres = v[r["id"]]
        return dict(id=r["id"], bearing_deg=f"{azimuth % 360:.2f}", distance_km=f"{metres/1000:.3f}")

    comparisons = []
    for p in probes:
        near = sorted(sites, key=lambda r: GEOD.inv(*coordinates(p), *coordinates(r))[2])
        q = position(p)
        different = next(r for r in near if campaign(r) != campaign(p))
        for label, r in (("nearest", near[0]), ("other_survey", different)):
            q[label] = r["id"]
            q[label + "_km"] = f"{GEOD.inv(*coordinates(p), *coordinates(r))[2]/1000:.3f}"
            q[label + "_cm"] = r["source_value_cm"] if r["kind"] == "interval" else r["value_cm"]
        comparisons.append(q)
    reached = []
    for threshold in (0.5, 1, 2, 4, 8, 16, 32, 64):
        # An interval establishes reach up to its lower endpoint only.
        support = [r for r in sites if r["kind"] in {"measurement", "interval", "lower_limit"}
                   and float(r["value_cm"]) >= threshold]
        farthest = max(support, key=lambda r: v[r["id"]][2])
        reached.append(dict(level_cm=threshold, qualifying_sites=len(support), **position(farthest),
                            observed_cm=(farthest["source_value_cm"] if farthest["kind"] == "interval"
                                         else farthest["value_cm"])))
    return comparisons, reached


def build():
    rows = []
    gps_stations(rows)
    logs = profiles(rows)
    radio(rows)
    transform, controls, alternate = registration(rows)
    supplementary(rows)
    checks = hudson_argentina.argentina(rows)
    root = ROOT / "data/inputs"
    files = publication_files(SLUG, VENT, DEFINITION, rows, root / f"{STEM}-reported.csv", root / f"{STEM}-fitting.csv")
    probes, reaches = support(rows)
    files[AUDIT / "probe-support.csv"] = csv_bytes(list(probes[0]), probes)
    files[AUDIT / "outer-evidence.csv"] = csv_bytes(list(reaches[0]), reaches)
    links = sample_links(rows)
    files[AUDIT / "sample-links.csv"] = csv_bytes(list(links[0]), links)
    files[AUDIT / "map-control-check.csv"] = csv_bytes(list(controls[0]), controls)
    files[AUDIT / "map-transform.json"] = json_bytes(transform)
    files[AUDIT / "map-alternative.csv"] = csv_bytes(list(alternate[0]), alternate)
    files[AUDIT / "log-check.csv"] = csv_bytes(list(logs[0]), logs)
    files.update(checks)
    return files


def figures():
    """Generate annotated plates and original-pixel checks. Keep source rasters intact."""
    from matplotlib.font_manager import findfont
    from PIL import Image, ImageDraw, ImageFont

    folder = AUDIT / "figures"
    folder.mkdir(exist_ok=True)
    text = "# Figure readings\n\n"
    text += ("The two Puerto Ibáñez circles share a single 1.5 cm label. "
             "Each has a separate ID and both remain outside the fit. "
             "Red dots are towns. Orange contours carry no station values. "
             "All coordinates below are pixels from the upper left, increasing right and down. "
             "[Registration and review](../README.md#reading-the-two-figures)\n\n"
             "## Banks and Iven survey\n\n"
             "[Streeter et al. Fig. 1 and legend](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) · "
             "[Numbered map](banks-numbered.jpg) · [Control check](../map-control-check.csv)\n\n"
             "| No. | Evidence | Circle centre | Reading | Decision | Original pixels |\n"
             "|---:|---|---|---|---|---|\n")
    font = ImageFont.truetype(findfont("DejaVu Sans"), 18)
    title = ImageFont.truetype(findfont("DejaVu Sans:weight=bold"), 20)
    ink, accent = "#173340", "#ac104e"

    def pointer(draw, x, y, dx, dy, number):
        # Leave the mark visible. Begin the leader just outside it.
        length = abs(complex(dx, dy))
        start = (x+12*dx/length, y+12*dy/length)
        end = (x+dx, y+dy)
        draw.line((start, end), width=6, fill="white")
        draw.line((start, end), width=3, fill=accent)
        draw.ellipse((x+dx-16, y+dy-16, x+dx+16, y+dy+16), fill=accent, outline="white", width=2)
        draw.text(end, str(number), font=title, anchor="mm", fill="white")

    bank = Image.open(DATA / "Streeter-F1.png").convert("RGB")
    panel = bank.copy()
    draw = ImageDraw.Draw(panel)
    offsets = [(-73, -4), (-60, 15), (67, -33), (-50, 35), (64, 1),
               (16, -53), (18, -55), (-54, -28), (-4, 58)]
    for i, (p, (dx, dy)) in enumerate(zip(read_csv(DATA / "Streeter-F1b.csv"), offsets, strict=True), 1):
        x, y = float(p["x"]), float(p["y"])
        pointer(draw, x, y, dx, dy, i)
        status = "Hold" if p["label_cm"].endswith("?") else "Fit"
        card = Image.new("RGB", (520, 422), "white")
        pen = ImageDraw.Draw(card)
        pen.text((18, 12), f"{i}   {p['ID']}    {p['label_cm']} cm    {status}", font=title, fill=ink)
        pen.text((18, 45), f"Fig. 1B   White circle   ({x:g}, {y:g}) px", font=font, fill=ink)
        crop = bank.crop((round(x)-80, round(y)-54, round(x)+80, round(y)+54))
        card.paste(crop.resize((480, 324), Image.Resampling.NEAREST), (20, 80))
        # Margin triangles locate the central point without disturbing the label.
        pen.polygon([(255, 73), (265, 73), (260, 79)], fill=accent)
        pen.polygon([(12, 237), (12, 247), (19, 242)], fill=accent)
        name = f"bank-{i}.png"
        card.save(folder / name)
        text += f"| {i} | {p['ID']} | {x:g}, {y:g} | {p['label_cm']} cm | {status} | [View]({name}) |\n"
    panel.save(folder / "banks-numbered.jpg", quality=95, subsampling=0)

    text += ("\n## Kratzmann sections\n\n"
             "[Journal Fig. 10 and legend](../../../sources/hudson-1991/Kratzmann-F10.jpg) · "
             "[Numbered journal columns](logs-numbered.jpg) · "
             "[Thesis Fig. 3.10](../../../sources/hudson-1991/Kratzmann-F310.png) · "
             "[Numbered thesis columns](thesis-numbered.png) · [Scale checks](../log-check.csv)\n\n"
             "Read from the lowest horizontal bed contact to the highest, across units A–D. "
             "The vertical spines project above the bed. The stars locate clast measurements. "
             "The three pixel coordinates give the journal column centre, base and top. "
             "The cards use the original journal pixels at twice their native size.\n\n"
             "| No. | Column | x, base y, top y | Figure 10 | Thesis | Fitted total | Original pixels |\n"
             "|---:|---|---|---:|---:|---:|---|\n")
    logs = Image.open(DATA / "Kratzmann-F10.jpg").convert("RGB")
    panel = logs.copy()
    draw = ImageDraw.Draw(panel)
    thesis = Image.open(DATA / "Kratzmann-F310.png").transpose(Image.Transpose.ROTATE_270).convert("RGB")
    other = ImageDraw.Draw(thesis)
    checks = {r["id"]: r for r in read_csv(AUDIT / "log-check.csv")}
    mids = (866, 1101, 1395, 1678, 1958, 2182, 2455, 2725)
    for i, (p, mid) in enumerate(zip(read_csv(DATA / "Kratzmann-F10.csv"), mids, strict=True), 1):
        key = "H91-K" + p["Locale"]
        check = checks[key]
        x, y = int(p["x_mid"]), float(p["top_y"])
        pointer(draw, x, y, 0, -48, i)
        pointer(other, mid, int(p["thesis_top_y"]), 0, -56, i)
        left = max(0, min(x-112, logs.width-224))
        crop = logs.crop((left, round(y)-22, left+224, logs.height))
        card = Image.new("RGB", (488, crop.height*2+122), "white")
        pen = ImageDraw.Draw(card)
        pen.text((18, 12), f"{i}   {key}    Fit {check['adopted_cm']} cm", font=title, fill=ink)
        pen.text((18, 45), f"Fig. 10    x {x}    base 1226    top {y:g} px", font=font, fill=ink)
        card.paste(crop.resize((448, crop.height*2), Image.Resampling.NEAREST), (20, 82))
        name = f"log-L{p['Locale']}.png"
        card.save(folder / name)
        text += (f"| {i} | {key} | {x}, 1226, {y:g} | {check['Fig10_cm']} cm | "
                 f"{check['Fig310_cm']} cm | {check['adopted_cm']} cm | [View]({name}) |\n")
    panel.save(folder / "logs-numbered.jpg", quality=95, subsampling=0)
    thesis.save(folder / "thesis-numbered.png")
    (folder / "README.md").write_text(text, encoding="utf-8")


def figure_receipt():
    folder = AUDIT / "figures"
    images = ["banks-numbered.jpg", "logs-numbered.jpg", "thesis-numbered.png"]
    images.extend(f"bank-{i}.png" for i in range(1, 10))
    images.extend(f"log-L{p['Locale']}.png" for p in read_csv(DATA / "Kratzmann-F10.csv"))
    return json_bytes({name: sha256((folder / name).read_bytes()).hexdigest() for name in images + ["README.md"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    for path, data in build().items():
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"Replay differs at {path}")
        else:
            path.write_bytes(data)
    receipt = AUDIT / "figures" / "checksums.json"
    arg = hudson_argentina.AUDIT / "checksums.json"
    if not args.verify:
        hudson_argentina.figures()
        arg.write_bytes(hudson_argentina.receipt())
    elif arg.read_bytes() != hudson_argentina.receipt():
        raise ValueError("Check the Argentine figure and readings")
    if args.figures:
        figures()
        receipt.write_bytes(figure_receipt())
    if args.verify and receipt.read_bytes() != figure_receipt():
        raise ValueError("Check the Hudson plates and reading cards")


if __name__ == "__main__":
    main()
