"""Rebuild the Ōsumi and Spfa-1 inputs from native GSJ features and field records."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from pyproj import Geod, Transformer

from benchmarks.source_documents import cited_documents
from benchmarks.european_airfall import COLUMNS, ROOT, SOURCE, accept, hold, json_bytes, read_csv, record
from benchmarks.sakurajima_satsuma import csv_bytes, sheet
from benchmarks.japanese_caldera_field_maps import check_local_charts, fukushima, nagaoka, yamagata
from src.empirical_isopach.core.fitting import fitting_bytes

K83 = "Kobayashi, Hayakawa and Aramaki (1983), Fig. 3 (p. 134)"
WORKBOOK = "Osumi thickness_table.xlsx"
WORKBOOK_HASH = "32806eb6734a0a6e0d246b5b4f32b12e451b3ab57e051f1a1c4e028cdd7dc8d5"
GEOD = Geod(ellps="WGS84")
CASES = {
    "aira-osumi": ("Aira_Osumi", (130 + 39/60 + 32/3600, 31 + 34/60 + 38/3600),
                   "Opening Ōsumi Plinian pumice fall of the Aira caldera-forming eruption."),
    "shikotsu-1": ("Shikotsu_1", (141.33339, 42.74822),
                   "Spfa-1 pumice and ash fallout of the Shikotsu caldera-forming eruption, including attributed distal ash."),
}


def features(slug, layer):
    """Read the actual coordinates, stable one-based record number and original DBF text."""
    folder = SOURCE / slug
    members = json.loads((folder / "upstream.json").read_text())["members"]
    with ZipFile(folder / "fall-points.zip") as archive:
        if set(archive.namelist()) != set(members):
            raise ValueError("GIS archive differs from the selected upstream members")
        parts = {}
        for name in members:
            if Path(name).stem == layer:
                data = archive.read(name)
                if sha256(data).hexdigest() != members[name]:
                    raise ValueError(f"Published GIS member changed: {name}")
                parts[Path(name).suffix.lower()] = data
    dbf, shp = parts[".dbf"], parts[".shp"]
    if b"JGD_2000" not in parts[".prj"].upper():
        raise ValueError("Unexpected source CRS")
    to_wgs = Transformer.from_crs(4612, 4326, always_xy=True)
    count, start, width = struct.unpack_from("<IHH", dbf, 4)
    fields = [(dbf[k:k+11].split(b"\0")[0].decode(), dbf[k+16]) for k in range(32, start - 1, 32)]
    offset = 100
    for i in range(count):
        number, words = struct.unpack_from(">ii", shp, offset)
        shape, x, y = struct.unpack_from("<idd", shp, offset + 8)
        if number != i + 1 or shape not in (1, 11) or dbf[start+i*width] != 32:
            raise ValueError(f"Unexpected point record in {layer}: {number}")
        offset += 8 + words * 2
        cursor = start + i * width + 1
        row = {}
        for name, length in fields:
            row[name] = dbf[cursor:cursor+length].decode(parts[".cpg"].decode().strip()).strip()
            cursor += length
        lon, lat = to_wgs.transform(x, y)
        yield number, f"{lon:.9f}", f"{lat:.9f}", row
    if offset != len(shp):
        raise ValueError(f"Unreviewed geometries in {layer}")


def field_records(slug, rows):
    by_id = {r["id"]: r for r in rows}
    for d in read_csv(SOURCE / slug / "field-records.csv"):
        key = d["id"]
        if key in by_id:
            r = by_id[key]
            if d["printed"] != r["source_value_cm"]:
                raise ValueError(f"Field decision does not match source at {key}")
            if d["site"]:
                r["site"] = d["site"]
            if slug == "shikotsu-1" and key == "S190":
                # Aoki et al. (2000), Table 1 C. Preserve the GSJ point in the profile.
                if (r["longitude"], r["latitude"]) != ("152.490000000", "40.053166667"):
                    raise ValueError(f"Review the position override for {key}")
                np.testing.assert_allclose([float(d["lon"]), float(d["lat"])],
                                           [152 + 29.43 / 60, 40 + 3.19 / 60], rtol=0, atol=1e-9)
                r["profile"] += f"; GSJ position {r['longitude']} E, {r['latitude']} N"
                r.update(longitude=d["lon"], latitude=d["lat"])
            r["reference"] += " / " + d["reference"]
            r.update(kind="", accepted_id="", reading="", value_cm="", upper_cm="")
        else:
            r = record(key, d["site"], d["lon"], d["lat"], d["printed"], d["source_class"], d["reference"])
            rows.append(r)
        if d["kind"]:
            accept(r, d["kind"], d["cm"], d["decision"], d["upper_cm"])
        else:
            hold(r, d["reading"], d["decision"], d["same_as"])


def osumi_map(rows):
    folder = SOURCE / "aira-osumi"
    by_id = {r["id"]: r for r in rows}
    selections = read_csv(folder / "map-readings.csv")
    def pixels(r):
        return [float(r["x_px"]), float(r["y_px"]), 1.]
    def coordinates(r):
        g = by_id[r["gsj_match"]]
        return [float(g["longitude"]), float(g["latitude"])]
    controls = [r for r in selections if r["control"] == "anchor"]
    affine = np.linalg.lstsq([pixels(r) for r in controls], [coordinates(r) for r in controls], rcond=None)[0]
    ticks = read_csv(folder / "map-controls.csv")
    graticule = []
    for axis in ("lon", "lat"):
        group = [r for r in ticks if r["axis"] == axis]
        graticule.append(np.linalg.lstsq([pixels(r) for r in group], [float(r["degrees"]) for r in group], rcond=None)[0])
    registration = []
    for s in selections:
        lon, lat = pixels(s) @ affine
        x, y = np.asarray(graticule) @ pixels(s)
        key, raw, match = s["id"], s["printed_cm"], s["gsj_match"]
        ref = f"{K83}, {key}, {s['observer']}"
        name = {"K83-69": "Igurusu (SA65011505)", "K83-21": "Shibushi profile", "K83-08": "West of Miyazaki profile"}.get(key, f"Ōsumi field site {key}")
        r = record(key, name, f"{lon:.4f}", f"{lat:.4f}", raw, "printed field symbol", ref)
        offset = None
        if match:
            offset = GEOD.inv(lon, lat, *coordinates(s))[2] / 1000
            if match.startswith("R") and offset > 0.65:
                raise ValueError(f"Registration no longer reconciles {key} to {match}")
            reason = "Same mapped literature station in the GSJ compilation. Use the native point once."
            if match.startswith("G"):
                reason = "Possible repeat of a nearby later GSJ exposure. Retain the surveyed locality once; the older symbol cannot establish an independent section."
            if key == "K83-42":
                reason = "Original label 17 cm corrects the compiled 15 cm at R007. Use the native coordinate once."
            hold(r, "", reason, match)
        else:
            accept(r, "lower_limit" if raw.endswith("+") else "measurement", raw.rstrip("+"),
                   "Labeled field point absent from the GIS master. Register its marker center against corresponding GSJ literature points.")
        rows.append(r)
        registration.append(dict(id=key, role=s["control"] or "candidate", native_match=match,
                                 longitude=f"{lon:.5f}", latitude=f"{lat:.5f}", native_offset_km="" if offset is None else f"{offset:.3f}",
                                 graticule_offset_km=f"{GEOD.inv(lon, lat, x, y)[2]/1000:.3f}"))
    return registration


def osumi():
    rows = []
    workbook = dict(sheet(SOURCE / "aira-osumi" / WORKBOOK, 1, expected_sha256=WORKBOOK_HASH))
    for prefix, suffix in (("G", "GSJ"), ("R", "Reference")):
        for n, lon, lat, f in features("aira-osumi", "Osumi_Pumice_Fall_points_" + suffix):
            key, raw = f"{prefix}{n:03d}", f["thickness"]
            name = f"Ōsumi {suffix} site {n}"
            ref = f"GSJ LVI 1 (2022), Osumi_Pumice_Fall_points_{suffix}, feature {n}"
            source_class = "GSJ field survey" if prefix == "G" else "GSJ literature compilation"
            detail = ""
            if prefix == "G" and n <= 33:
                c = workbook[n+2]
                value = c["C"].strip()
                if (int(c["A"]) != n or abs(float(value.rstrip("+"))*100 - int(raw)) > 1e-8
                        or abs(float(c["D"])-float(lat)) > 1e-7 or abs(float(c["E"])-float(lon)) > 1e-7):
                    raise ValueError(f"Open-file 721 join failed at {key}")
                name = c["B"] + " · " + c["G"].strip()
                ref += f"; Geshi and Nishihara (2021), OFR 721, {c['B']}, workbook row {n+2}, outcrop {n}"
                detail = f"{value} m | {c.get('H', '')} | {c.get('I', '')}"
            r = record(key, name, lon, lat, raw, source_class, ref, detail)
            if raw != "0":
                accept(r, "measurement", raw, "Published local Ōsumi fall thickness in centimetres.")
            rows.append(r)
    field_records("aira-osumi", rows)
    verify_osumi_positions(rows)
    registration = osumi_map(rows)
    fukushima(rows)
    nagaoka(rows)
    kasanohara(rows)
    return rows, registration


def kasanohara(rows):
    """Audit Kubota et al.'s contact elevations without using reconstructed bases as field thicknesses."""
    folder = SOURCE / "aira-osumi"
    transform = Transformer.from_crs(30162, 4326, always_xy=True)
    category = {"ボ": "borehole", "露頭": "outcrop", "電探": "electrical sounding",
                "井戸": "well", "湧水": "spring"}
    for source in read_csv(folder / "kubota-appendix3.csv"):
        site, method = source["id"], category[source["type"]]
        lon = lat = ""
        if source["x_m"] and source["y_m"]:
            east, north = transform.transform(float(source["x_m"]), float(source["y_m"]))
            lon, lat = f"{east:.6f}", f"{north:.6f}"
        roof, base = source["os_top_m"], source["os_base_m"]
        raw = f"A-Os roof {roof or 'blank'}, base {base or 'blank'} m T.P."
        ref = (f"Kubota et al. (2005), Appendix III, ID {site}, p. {source['page']}, "
               "https://www.naro.go.jp/publicity_report/publication/archive/files/203-8.pdf")
        r = record("K05-" + site, f"Kasanohara {method} {site}", lon, lat, raw, method, ref)
        underlying = [Decimal(source[key]) for key in ("gravel_top_m", "rock_top_m") if source[key]]
        if site == "2001":
            # W3 is independently surveyed and both contacts are printed in the primary core log.
            w3 = (130 + 53/60 + 15/3600, 31 + 24/60 + 35/3600)
            if GEOD.inv(east, north, *w3)[2] > 35 or (roof, base) != ("26.5", "16.3"):
                raise ValueError("W3 appendix coordinate/contact cross-check failed")
            r.update(site="W3, Asahibaru Park, Kanoya", longitude=f"{w3[0]:.7f}", latitude=f"{w3[1]:.7f}")
            r["reference"] += ", §II.2 and Appendix I, p. 97"
            accept(r, "measurement", "1025", "Recovered primary pumice from 54.45 to 64.70 m below ground, between Ito ignimbrite and Haraigawa clay. Its logged 10.25 m agrees with the rounded 10.2 m appendix difference. Use the wellhead coordinate once.")
        elif method == "borehole" and base and underlying and site != "5217":
            # The clay, gravel or basement can be far below the pumice. Only the interval it encloses is secure.
            floor = max(underlying)
            top = Decimal(roof or source["ground_m"])
            if floor > Decimal(base) or floor >= top:
                raise ValueError(f"Recheck underlying marker at {site}")
            ceiling = int((top - floor) * 100)
            start = "the published pumice roof" if roof else "the surveyed ground surface"
            accept(r, "upper_limit", str(ceiling),
                   f"Conditional preserved-inventory ceiling from {start} ({top} m T.P.) to the separately tabulated underlying gravel or bedrock ({floor} m T.P.). The paper used regional thicknesses to estimate some unobserved bases. Use the enclosing interval once and test omission for erosion or uncertain lithologic contacts.")
        elif not (roof or base):
            hold(r, "", "The published fields concern water, ground, gravel or basement. No A-Os contact or calibrated absence is reported.")
        elif method == "spring":
            hold(r, "", "All 17 spring rows put the base at the springhead and the roof exactly 5 m above it. The standardized thickness is an aquifer reconstruction.")
        elif method == "electrical sounding":
            hold(r, "", "The electrical interpretation lacks a local bed log or resolution that separates the pumice from the overlying permeable Ito unit.")
        elif roof and base and Decimal(base) > Decimal(roof):
            hold(r, "", "The printed contact elevations are inverted. Swapping the entries would invent the original thickness.")
        elif site == "5217":
            hold(r, "", "The roof is at the present surface. Overburden loss and the unflagged basal reconstruction prevent bounding the original deposit from the preserved package.")
        else:
            hold(r, "", "Target horizon in the compilation. The authors estimated some unseen bases using regional thickness and neighbours. The printed row lacks an independently enclosing deeper marker or original log identifying both contacts. The candidate roof–base difference is preserved in the source table.")
        rows.append(r)


def verify_osumi_positions(rows):
    folder = SOURCE / "aira-osumi"
    by_id = {r["id"]: r for r in rows}
    to_wgs = Transformer.from_crs(4301, 4326, always_xy=True)

    def degrees(dms):
        deg, minutes, seconds = map(float, dms.split())
        return deg + minutes / 60 + seconds / 3600

    def check(station, lon, lat, tolerance):
        row = by_id[station["id"]]
        if GEOD.inv(lon, lat, float(row["longitude"]), float(row["latitude"]))[2] > tolerance:
            raise ValueError(f"Field position mismatch for {row['id']}")

    for station in read_csv(folder / "museum-stations.csv"):
        lon, lat = to_wgs.transform(degrees(station["adopted_longitude_dms_e"]),
                                    degrees(station["latitude_dms_n"]))
        check(station, lon, lat, 5)
    for station in read_csv(folder / "kawai-miyake-table1.csv"):
        lon, lat = to_wgs.transform(degrees(station["lon_dms"]), degrees(station["lat_dms"]))
        check({"id": f"KM99-{int(station['n']):02d}"}, lon, lat, 5)
    for station in read_csv(folder / "historical-positions.csv"):
        n = 2 ** int(station["zoom"])
        x = (int(station["tile_x"]) + float(station["x_px"]) / 256) / n
        y = (int(station["tile_y"]) + float(station["y_px"]) / 256) / n
        check(station, x * 360 - 180, np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * y)))), 10)


def check_cruise_positions(rows):
    folder = SOURCE / "shikotsu-1"
    controls = read_csv(folder / "md179-controls.csv")
    transforms = {}
    for axis in ("lon", "lat"):
        group = [r for r in controls if r["axis"] == axis]
        transforms[axis] = np.polyfit([float(r["pixel"]) for r in group],
                                      [float(r["degrees"]) for r in group], 1)
    for site in read_csv(folder / "md179-position.csv"):
        mapped = [np.polyval(transforms[a], float(site[c])) for a, c in (("lon", "x_px"), ("lat", "y_px"))]
        if site["ship_longitude"]:
            position = [float(site[k]) for k in ("ship_longitude", "ship_latitude")]
            if GEOD.inv(*mapped, *position)[2] > 150:
                raise ValueError("Cruise map and navigated core positions disagree")
        else:
            position = np.round(mapped, 4)
        horizons = [r for r in rows if r["id"].startswith(site["site"] + "-")]
        if not horizons:
            raise ValueError(f"Missing horizons for {site['site']}")
        for r in horizons:
            np.testing.assert_allclose(position, [float(r["longitude"]), float(r["latitude"])], rtol=0, atol=1e-7)


def shikotsu():
    rows = []
    for n, lon, lat, f in features("shikotsu-1", "Shikotsu_Pumice_Fall_Deposit_thickness"):
        key, raw = f"S{n:03d}", f["Thickness1"]
        r = record(key, f"Spfa-1 site {n}", lon, lat, raw, "GSJ Spfa-1 point", f"GSJ LVI 2 (2022), Shikotsu_Pumice_Fall_Deposit_thickness, feature {n}",
                   f"Thickness1={raw}; numeric display field Thickness={f['Thickness']}")
        if raw in ("?", "Tr"):
            hold(r, "unclear_thickness" if raw == "?" else "occurrence_only",
                 "Unquantified thickness." if raw == "?" else "Trace reported. No continuous thickness or site-specific recognition threshold is documented.")
        else:
            literal = raw.rstrip("?")
            m = re.fullmatch(r"([<>]?)(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?", literal)
            if not m:
                raise ValueError(f"Unreviewed field notation {raw}")
            sign, value, end = m.groups()
            kind = {"<":"upper_limit", ">":"lower_limit"}.get(sign, "interval" if end else "measurement")
            reason = "Use the literal GSJ thickness in cm."
            if raw.endswith("?"):
                reason += " The release legend marks this numerical reading as estimated."
            if sign and end:
                reason += " The greater-than sign establishes only the smaller endpoint as a secure minimum."
            accept(r, kind, value, reason, end if kind == "interval" else "")
        rows.append(r)
    field_records("shikotsu-1", rows)
    check_cruise_positions(rows)
    check_local_charts(rows)
    return rows, yamagata(rows)


def survey_coverage(rows, vent):
    """Count independent accepted sites and unfitted archive probes in fixed geodesic bins."""
    sectors = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    edges = (0, 25, 50, 100, 250, 500)
    kinds = ("measurement", "lower_limit", "upper_limit", "interval", "archive_probe")
    counts = Counter()
    for row in rows:
        kind = row["kind"]
        if not kind:
            if not (row["reading"] and not row["accepted_id"] and row["longitude"] and row["latitude"]):
                continue
            kind = "archive_probe"
        bearing, _, metres = GEOD.inv(*vent, float(row["longitude"]), float(row["latitude"]))
        sector = sectors[int(((bearing + 22.5) % 360) // 45)]
        band = max(edge for edge in edges if edge <= metres / 1000)
        counts[sector, band, kind] += 1
    for sector in sectors:
        for i, lower in enumerate(edges):
            yield {"sector": sector, "from_km": lower, "to_km_exclusive": (edges[i + 1] if i + 1 < len(edges) else ""),
                   **{kind: counts[sector, lower, kind] for kind in kinds}}


def build(slug):
    rows, registration = osumi() if slug == "aira-osumi" else shikotsu()
    stem, vent, definition = CASES[slug]
    data = ROOT / "data/eruptions"
    if slug == "shikotsu-1":
        # The legacy Shikotsu_1 pair is the signed input to the wrapped archive.
        data = ROOT / "data/replay"
        reported, fitting = (data / f"{slug}-field-review-{role}.csv" for role in ("reported", "fitting"))
    else:
        reported, fitting = data / f"{stem}.csv", data / f"{stem}_fit.csv"
    files = publication_files(slug, vent, definition, rows, reported, fitting)
    if registration:
        audit = ROOT / "data/audits" / slug
        files[audit / "map-registration.csv"] = csv_bytes(list(registration[0]), registration)
    return files


def publication_files(slug, vent, definition, rows, reported_file, fitting_file, *, source_dir=None):
    """Serialize reviewed evidence, accepted tables, archive probes and their receipt."""
    vent_lon, vent_lat = (f"{value:.9f}" for value in vent)
    ids = {r["id"] for r in rows if r["kind"]}
    if len(set(r["id"] for r in rows)) != len(rows) or any(r["accepted_id"] and r["accepted_id"] not in ids for r in rows):
        raise ValueError("Duplicate evidence ID or unresolved site cross-reference")
    fitted, probes = [], []
    for r in rows:
        kind, value = r["kind"], r["value_cm"]
        if kind:
            fitted.append({
                "EvidenceID": r["id"], "Site": r["site"],
                "Lon": r["longitude"], "Lat": r["latitude"],
                "Vent Lon": vent_lon, "Vent Lat": vent_lat, "Kind": kind,
                "Thickness": value if kind == "measurement" else "",
                "Limit_cm": value if kind in ("lower_limit", "upper_limit") else "",
                "Lower_cm": value if kind == "interval" else "",
                "Upper_cm": r["upper_cm"], "Reference": r["reference"],
            })
        elif r["reading"] and not r["accepted_id"] and r["longitude"] and r["latitude"]:
            probes.append(dict(id=r["id"], name=r["site"], longitude=float(r["longitude"]), latitude=float(r["latitude"]),
                               reading=r["reading"], confidence=r["source_class"], reference=r["reference"], inspection=r["decision"]))
    reported = csv_bytes(COLUMNS, fitted)
    with TemporaryDirectory() as temp:
        path = Path(temp) / "reported.csv"
        path.write_bytes(reported)
        effective = fitting_bytes(path)
    audit = ROOT / "data/audits" / slug
    files = {reported_file: reported, fitting_file: effective,
             audit / "localities.csv": csv_bytes(list(rows[0]), rows),
             audit / "archive-sites.json": json_bytes(dict(schema="tephra-archive-evidence-v1", sites=probes, scenarios=[]))}
    coverage = list(survey_coverage(rows, vent))
    files[audit / "coverage.csv"] = csv_bytes(list(coverage[0]), coverage)
    archived_sources = {
        ("aira-osumi", "osumi_thickness_text.docx"): "530f494c17d6382aa0cd617b08359bc1bf8fa14af3954e6c9c442e182087b5ab",
        ("hudson-1991", "Streeter-F1.png"): "3d9de5283b602bfd6b4118ac9f2451321f575f269829e90550322d7462791255",
    }
    sources = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted((source_dir or SOURCE / slug).iterdir()) if p.is_file() and p.suffix != ".md"}
    sources.update(cited_documents(source_dir or SOURCE / slug))
    non_redistributable = {"osumi_thickness_text.docx"}
    for (case_slug, fname), digest in archived_sources.items():
        if case_slug == slug and fname not in sources:
            reason = "non-redistributable third-party source" if fname in non_redistributable else "archived in v0-data-sources-archive"
            print(f"{fname}: absent locally ({reason}); bytes not verified live.")
            sources[fname] = digest
    sources = dict(sorted(sources.items()))
    files[audit / "provenance.json"] = json_bytes(dict(cases={"principal":dict(definition=definition, sha256=sha256(reported).hexdigest())},
        fitting_sha256=sha256(effective).hexdigest(), rows_reviewed=len(rows), rows_fitted=len(fitted), vent_lonlat=vent,
        distinct_fitted_coordinates=len({(r["Lon"],r["Lat"]) for r in fitted}), reported_events=dict(Counter(r["Kind"] for r in fitted)),
        archive_records=len(probes), source_sha256=sources))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    unknown = set(args.cases) - CASES.keys()
    if unknown:
        parser.error(f"Unknown case(s): {', '.join(sorted(unknown))}")
    for slug in args.cases or CASES:
        for path, content in build(slug).items():
            if args.verify:
                if path.read_bytes() != content:
                    raise ValueError(f"Source replay disagrees with {path}")
            else:
                path.write_bytes(content)


if __name__ == "__main__":
    main()
