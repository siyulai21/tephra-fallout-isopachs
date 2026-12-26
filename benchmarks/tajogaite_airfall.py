"""Rebuild the 2021 Tajogaite field ledger, maps' input tables and source diagnostics."""
import argparse
import csv
import io
from collections import Counter, defaultdict
from decimal import Decimal
import gzip
from hashlib import sha256
import json
from math import floor, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import re
from struct import unpack_from
from zipfile import ZipFile

from pyproj import CRS
import shapely
from shapely.geometry import shape

from benchmarks.european_airfall import ROOT, accept, hold, json_bytes, read_csv, record
from benchmarks.japanese_caldera_airfall import publication_files
from benchmarks.sakurajima_satsuma import csv_bytes, sheet
from benchmarks.tajogaite_outcrops import GEOD, INVERSE, PROJECT, SLUG, SRC, outcrops
from benchmarks.tajogaite_sources import VENT
from src.empirical_isopach.core.fitting import fitting_bytes

AUDIT = ROOT / "data/audits" / SLUG
REPORTED = ROOT / "data/replay/tajogaite-2021-field-surveys-reported.csv"
FITTING = ROOT / "data/replay/tajogaite-2021-field-surveys-fitting.csv"
TARGET = ("La Palma, 19 September–13 December 2021. Bulk ash and lapilli fallout from the "
          "Tajogaite eruption, with preserved field totals and early primary fall components as minima.")
ROMERO = "Romero et al. (2022), https://doi.org/10.1016/j.jvolgeores.2022.107642"
ROMERO_SHA = "e14f1e2215948fb93a59c01e7f50558fc90154818b1911e5248520d5a6595723"
ASH_SHA = "3c79ab6f15051282afa614aa328ed7cb60923bee472fc70f8b5c61a0a74e2466"
COINCIDENT = {166: 145, 167: 146, 186: 183, 211: 197, 403: 398, 404: 402, 405: 399}
FIELD_END = 415
N_SURVEY = 481


def shatto_features():
    """Join the signed DBF, PointZ and index by physical record, retaining literal text."""
    path = SRC / "ash-points.zip"
    if sha256(path.read_bytes()).hexdigest() != ASH_SHA:
        raise ValueError("Shatto vector source changed")
    with ZipFile(path) as z:
        members = {suffix: z.read(f"ash-points/ash-points.{suffix}") for suffix in
                   ("shp", "dbf", "shx", "prj", "cpg")}
    shp, dbf, shx = (members[k] for k in ("shp", "dbf", "shx"))
    if CRS.from_wkt(members["prj"].decode()).to_epsg() != 32628 or members["cpg"] != b"UTF-8":
        raise ValueError("Unexpected point CRS or character set")
    count, start, width = unpack_from("<IHH", dbf, 4)
    columns = [(dbf[b:b + 11].split(b"\0")[0].decode(), chr(dbf[b + 11]), dbf[b + 16])
               for b in range(32, start - 1, 32)]
    if count != N_SURVEY or columns != [("fid", "N", 20), ("ash_field", "C", 254), ("ash_idw", "N", 24)]:
        raise ValueError("Expected the original ash_field text and numeric IDW field")
    if width != 299 or len(shx) != 100 + 8 * count or unpack_from("<i", shp, 32)[0] != 11:
        raise ValueError("Unexpected DBF, SHX or SHP layout")
    offset = 100
    seen, repeats = {}, {}
    for i in range(count):
        fid, words = unpack_from(">ii", shp, offset)
        point, x, y, z = unpack_from("<iddd", shp, offset + 8)
        if (point != 11 or fid != i + 1 or words != 14 or
                unpack_from(">ii", shx, 100 + i * 8) != (offset // 2, words)):
            raise ValueError(f"Point/index mismatch at record {i + 1}")
        offset += 8 + words * 2
        block = dbf[start + i * width:start + (i + 1) * width]
        if block[:1] != b" " or int(block[1:21]) != fid:
            raise ValueError(f"Deleted or misaligned DBF record {fid}")
        if (x, y) in seen:
            repeats[fid] = seen[x, y]
        seen[x, y] = fid
        raw = block[21:275].decode().strip()
        idw = block[275:].decode().strip()
        if not re.fullmatch(r"\d+(?:\.\d+)?", raw) and (fid, raw) != (248, "45?"):
            raise ValueError(f"Unknown ash_field text at {fid}")
        lon, lat = INVERSE.transform(x, y)
        if not (-18.02 < lon < -17.70 and 28.44 < lat < 28.88):
            raise ValueError(f"Not on the island grid at {fid}")
        yield fid, x, y, z, f"{lon:.9f}", f"{lat:.9f}", raw, idw
    if offset != len(shp) or repeats != COINCIDENT:
        raise ValueError("Recheck the seven position matches")


def classify_survey(row, fid):
    raw = row["source_value_cm"]
    if fid > FIELD_END:
        hold(row, "", "Inferred surface-height sample. The field party describe 66 such points. No direct bed contacts.")
    elif fid in (167, 403, 404, 405):
        parent = f"S{COINCIDENT[fid]:03}"
        row["related_id"] = parent
        hold(row, "", "Exact position and reading repeat. Use the earlier record once.", parent)
    elif fid == 166:
        row["related_id"] = "S145"
        hold(row, "", "Exact repeat of the same zero. Keep one inspected location.")
    elif fid in (183, 186, 197, 211):
        paired = {183: 186, 186: 183, 197: 211, 211: 197}[fid]
        row["related_id"] = f"S{paired:03}"
        hold(row, "unclear_thickness" if raw != "0" else "",
             "Coincident zero and positive field entries with no visit order or correction key. Keep one unresolved position.")
    elif fid == 248:
        row["related_id"] = "S321"
        hold(row, "", "Questioned 45? with null DBF interpolation field. S321 is 3.98 m away with unqualified 45 cm. No extra observation.")
    elif fid == 254:
        hold(row, "unclear_thickness", "163 cm exceeds the stated 150 cm digging limit. No separate description of the exposure or contacts.")
    elif raw == "0":
        if fid == 327:
            row["related_id"] = "S289"
        hold(row, "inspected_no_bed", "Field zero. No site detection threshold or bound on airborne deposition before disturbance.")
    elif 0 < float(raw) < 150:
        accept(row, "measurement", raw, "Positive post-eruption field depth in cm on a surface reported flat and undisturbed.")
    else:
        raise ValueError(f"Unreviewed Shatto value at {fid}")


def shatto():
    cells = read_csv(SRC / "idw-cells.csv")
    footprint = json.loads((SRC / "idw-footprint.json").read_text())
    x0, dx, _, y0, _, dy = footprint["geotransform"]
    if len(cells) != N_SURVEY:
        raise ValueError("Check raster sample count")
    ledger, geo, errors = [], [], []
    for fid, x, y, z, lon, lat, raw, idw in shatto_features():
        field = fid <= FIELD_END
        cell = cells[fid - 1]
        if (int(cell["fid"]) != fid or int(cell["col_0"]) != floor((x - x0) / dx)
                or int(cell["row_0"]) != floor((y - y0) / dy)):
            raise ValueError(f"Raster sampling mismatch at {fid}")
        if idw == "*" * 24:
            if fid != 248:
                raise ValueError("Additional DBF null")
            diff = ""
        else:
            if float(raw) != float(idw):
                raise ValueError(f"DBF fields differ at {fid}")
            residual = float(cell["raster_cm"]) - float(raw)
            errors.append((fid, residual))
            diff = f"{residual:.7f}"
        ref = (f"Shatto et al. (2023), https://doi.org/10.5281/zenodo.8338991, ash-points fid {fid}, "
               "ash_field (cm). Methods https://doi.org/10.1016/j.dib.2023.109949")
        r = record(f"S{fid:03}", f"Shatto {fid}", lon, lat, raw,
                   "field series" if field else "DSM minus DTM series", ref)
        r.update(stage="post-eruption", position_source=f"ash-points.shp PointZ {fid}", related_id="")
        classify_survey(r, fid)
        ledger.append(r)
        geo.append(dict(id=r["id"], utm28n_east_m=repr(x), utm28n_north_m=repr(y), shp_z=repr(z),
                        ash_field=raw, ash_idw=idw, **cell, raster_minus_raw_cm=diff))
    residuals = [err for _, err in errors]
    sse = sum(e * e for e in residuals)
    diagnostics = dict(numeric_pairs=len(residuals), dbf_numeric_matches=len(residuals),
        sampled_rmse_cm=round(sqrt(sse / len(residuals)), 6),
        sse_fraction_at_conflicts=round(sum(e**2 for f, e in errors if f in (183, 186, 197, 211)) / sse, 6),
        drone_below_300=sum(float(r["source_value_cm"]) < 300 for r in ledger[FIELD_END:]),
        drone_below_150=sum(float(r["source_value_cm"]) < 150 for r in ledger[FIELD_END:]))
    return ledger, geo, diagnostics


def lava_footprints():
    """Native Copernicus projected comparisons. Never turn an ash polygon into a point."""
    flows = {}
    with ZipFile(SRC / "emsr546-areas.zip") as z:
        for mon in (13, 18, 63):
            data = json.loads(z.read(f"EMSR546_AOI01_GRA_MONIT{mon}_observedEventA_r1_v1.json"))
            events = [r for r in data["features"] if r["properties"]["obj_desc"] == "Lava flow"]
            if len(events) != {13: 3, 18: 13, 63: 1}[mon]:
                raise ValueError("Unexpected lava records")
            projected = [shapely.transform(shape(r["geometry"]), PROJECT.transform, interleaved=False)
                         for r in events]
            flow = shapely.union_all([shapely.make_valid(p) for p in projected])
            if not flow.is_valid or abs(flow.area - sum(f["properties"]["area"] * 1e4 for f in events)) > 3000:
                raise ValueError(f"Check lava geometry for MONIT{mon}")
            flows[mon] = flow
    return flows


def minutes(raw, degree):
    # North and west are in the headings. B10 lacks the trailing prime.
    m = re.fullmatch(r"\s*(\d+)°\s*(\d+\.\d+)'?\s*", raw)
    if not m or int(m[1]) != degree or Decimal(m[2]) >= 60:
        raise ValueError(f"Unexpected degree/decimal-minute coordinate {raw!r}")
    return Decimal(degree) + Decimal(m[2]) / 60


def romero():
    rows, logs = [], []
    saved = dict(sheet(SRC / "romero-lu.zip", 1, expected_sha256=ROMERO_SHA))
    if saved[1]["D"] != "LAYER & THICKNESS (cm)" or [saved[2][k] for k in "BCDEFGH"] != [
            "LATITUDE N", "LONGITUDE W", "LU1.1-1.2", "LU1.3-1.5", "LU1.6", "LU2.1-2.4", "TOTAL"]:
        raise ValueError("Review the LU unit and layer headings")
    if [i for i, v in saved.items() if i > 2 and "B" in v] != list(range(3, 24)):
        raise ValueError("Check the 21 layer-resolved survey sites")
    for n in range(3, 24):
        cells = saved[n]
        components = [Decimal(cells[k]) for k in "DEFG"]
        value = sum(components)
        if min(components) < 0 or value <= 0 or abs(value - Decimal(cells["H"])) > Decimal("1E-12"):
            raise ValueError(f"Revisit the four LU cells at row {n}")
        cm = format(value.normalize(), "f")
        lat = f"{minutes(cells['B'], 28):.8f}"
        lon = f"{-minutes(cells['C'], 17):.8f}"
        ref = f"{ROMERO}, Supplementary Material 2, Tephra thickness B{n}:H{n} (cm)."
        r = record(f"R{n:02}", f"Romero row {n}", lon, lat, cm, "primary early fallout", ref,
                   " + ".join(cells[k] for k in "DEFG"))
        r.update(stage="1–11 October field survey", position_source=f"Tephra thickness B{n}:C{n}", related_id="")
        if n == 5:
            hold(r, "unclear_thickness", "Within the early and final lava outlines. Coordinate, exposure date and preservation uncertain.")
        else:
            accept(r, "lower_limit", cm, "Sum of disjoint primary fall components D:G, checked against H. Later fall is missing. Assumes retention of the measured early bed.")
        if n == 8:
            r["decision"] += " Bonechi et al. report the same depth at the viewpoint. See the separate placement check."
        logs.append(dict(id=r["id"], row=n, **{saved[2][k]: cells[k].strip() for k in "BCDEFGH"},
                         sum_cm=cm, longitude=lon, latitude=lat))
        rows.append(r)
    return rows, logs


def auxiliary():
    candidates = []
    for s in read_csv(SRC / "bonadonna-trays.csv"):
        code = s["tray"]
        ref = (f"Bonadonna et al. (2023), Supplementary Table S3, {code}. "
               "https://doi.org/10.3389/feart.2023.1166073.s012")
        r = record(code, f"Tray {code}", s["longitude"], s["latitude"], "", "tray loading", ref,
                   f"{s['kg_m2_29_31_oct']}, {s['kg_m2_31_oct_04_nov']} kg/m² in successive 2- and 4-day windows")
        r.update(stage="29 October–4 November 2021", position_source="Table S3", related_id="")
        hold(r, "occurrence_only", "Partial mass per area. No direct local bulk-depth equivalent for these tray windows.")
        candidates.append(r)
    for i, s in enumerate(read_csv(SRC / "pares-samples.csv"), 1):
        names = s["codes"]
        ref = f"Parés et al. (2022), Table 1, {names}. https://doi.org/10.3390/geosciences12070271"
        r = record(f"P{i}", s["location"], "-" + s["longitude_w"], s["latitude_n"], "", s["sample_type"], ref, names)
        r.update(stage="2021 eruption", position_source="Table 1", related_id="")
        if s["sample_type"] == "Lapilli":
            hold(r, "occurrence_only", "Magnetic sample from lapilli. No bed measurement or sample limits.")
        else:
            hold(r, "", "Lava sample. No airborne-deposit reading.")
        candidates.append(r)
    for entry in read_csv(SRC / "additional-sites.csv"):
        r = record(entry["id"], entry["site"], "", "", entry["source_value_cm"], entry["source_class"],
                   entry["reference"], entry["profile"])
        r.update(stage=entry["stage"], position_source=entry["position_source"], related_id=entry["related_id"])
        hold(r, entry["reading"], entry["decision"])
        candidates.append(r)
    return candidates


def placement(rows):
    flows = lava_footprints()
    land = shapely.from_geojson(gzip.decompress((SRC / "la-palma-ign-2026.geojson.gz").read_bytes()))
    shapely.prepare(land)
    checks = []
    surveyed = [r for r in rows if r["id"].startswith("S") and r["kind"]]
    for r in rows:
        if not r["longitude"]:
            continue
        pos = float(r["longitude"]), float(r["latitude"])
        point = shapely.Point(*PROJECT.transform(*pos))
        on_island = bool(shapely.intersects_xy(land, *pos))
        az, _, distance = GEOD.inv(*VENT, *pos)
        nearest, label = min((GEOD.inv(*pos, float(s["longitude"]), float(s["latitude"]))[2], s["id"])
                             for s in surveyed if s["id"] != r["id"])
        # Positive separation is outside, negative separation inside the flow polygon.
        offsets = {f"flow{mon}_m": round(flow.boundary.distance(point) * (-1 if flow.covers(point) else 1), 1)
                   for mon, flow in flows.items()}
        if r["kind"] and (not on_island or offsets["flow63_m"] < 0):
            raise ValueError(f"Check accepted location {r['id']} against land or lava")
        checks.append(dict(id=r["id"], distance_m=round(distance, 1), bearing_deg=round(az % 360, 2),
                           ign_land=int(on_island), **offsets, nearest_other_shatto=label,
                           separation_m=round(nearest, 1)))
    return checks


def sensitivity_inputs(reported):
    """Predeclare source contrasts without changing the registered observations."""
    original = list(csv.DictReader(io.StringIO(reported.decode())))
    sections = [r["EvidenceID"] for r in original if r["EvidenceID"].startswith("LP")]
    early = [r["EvidenceID"] for r in original if r["Kind"] == "lower_limit"]
    contrasts = {
        "without-early": (early, "Omit the October components. Test the combination of interim and preserved depths."),
        "without-outcrops": (sections, "Omit the nine section totals and retain the October components."),
        "without-lp35": (["LP35"], "Omit the southwestern section near the mapped lava margin."),
        "lp35-san-nicolas": ([], "Assume a common exposure and use the alternate 147 cm log at the unchanged LP35 position."),
        "without-map-positions": (["LP31", "LP42", "LP55"], "Omit the three labels needing positions from the earlier map."),
        "with-s254": ([], "Assume a suitable exposure at S254 allowed a direct 163 cm reading beyond the stated 150 cm digging limit."),
        "without-built-positions": (["S003", "S025", "S074", "S083"], "Omit all accepted coordinates within a current building footprint and over built surfaces on 2021 orthophotos."),
    }
    variants = {}
    design = {}
    for name, (omitted, reason) in contrasts.items():
        rows = [r.copy() for r in original if r["EvidenceID"] not in omitted]
        if len(rows) != len(original) - len(omitted):
            raise ValueError(f"Unknown omission in {name}")
        if name == "with-s254":
            (candidate,) = [r for r in shatto()[0] if r["id"] == "S254"]
            if candidate["kind"] or candidate["source_value_cm"] != "163":
                raise ValueError("Revisit the S254 contrast")
            loc = next(i for i, r in enumerate(rows) if r["EvidenceID"] == "S255")
            extra = {k: "" for k in original[0]}
            extra.update(EvidenceID=candidate["id"], Site=candidate["site"], Kind="measurement",
                         Lon=candidate["longitude"], Lat=candidate["latitude"],
                         Thickness=candidate["source_value_cm"], Reference=candidate["reference"])
            extra.update({k: original[0][k] for k in ("Vent Lon", "Vent Lat")})
            rows.insert(loc, extra)
        if name == "lp35-san-nicolas":
            (site,) = [r for r in rows if r["EvidenceID"] == "LP35"]
            if site["Thickness"] != "182":
                raise ValueError("Revisit the San Nicolás contrast")
            site.update(Thickness="147", Reference=f"{ROMERO}, Fig. 6A. Alternative assignment at LP35 only.")
        raw = csv_bytes(list(original[0]), rows)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "reported.csv"
            path.write_bytes(raw)
            fit = fitting_bytes(path)
        variants[name] = {"reported.csv": raw, "fitting.csv": fit}
        design[name] = dict(reason=reason, omitted_ids=omitted, added_ids=["S254"] if name == "with-s254" else [], n=len(rows),
                            reported_sha256=sha256(raw).hexdigest(), fitting_sha256=sha256(fit).hexdigest())
    return variants, design


def build():
    survey, probes, diagnostics = shatto()
    sections, extra, reference = outcrops()
    partial, component_log = romero()
    rows = survey + sections + partial + auxiliary()
    published = {r["id"] for r in rows}
    if any(r["related_id"] and r["related_id"] not in published for r in rows):
        raise ValueError("Missing linked observation")
    if tuple(round(reference["origin_fits"][0][k], 4) for k in ("longitude", "latitude")) != VENT:
        raise ValueError("Revisit the origin and all geographic diagnostics")
    mapped = placement(rows)
    files = publication_files(SLUG, VENT, TARGET, rows, REPORTED, FITTING)
    extra.update({"shatto-points": probes, "romero-components": component_log, "placement": mapped})
    for name, table in extra.items():
        files[AUDIT / (name + ".csv")] = csv_bytes(list(table[0]), table)
    files[AUDIT / "diagnostics.json"] = json_bytes(dict(**diagnostics, **reference))
    _, design = sensitivity_inputs(files[REPORTED])
    files[AUDIT / "sensitivity-design.json"] = json_bytes(design)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--sensitivities", type=Path, help="Also materialize the source contrasts here")
    args = parser.parse_args()
    files = build()
    if args.sensitivities:
        variants, _ = sensitivity_inputs(files[REPORTED])
        for name, pair in variants.items():
            for role, payload in pair.items():
                files[args.sensitivities / name / role] = payload
    for path, payload in files.items():
        if args.verify:
            if path.read_bytes() != payload:
                raise ValueError(f"Audit output differs at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
    print(f"Tajogaite 2021, {len(files)} outputs {'verified' if args.verify else 'written'}")


if __name__ == "__main__":
    main()
