"""Audit the Sacarosa evidence and regenerate signed site tables.

No model, inferred contour, or lithic/chemical score supplies a thickness.
The optional alternatives are diagnostic editions, separate from the inputs.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from benchmarks import andes_misti_c100 as c100
from benchmarks import andes_misti_crosswalk as cross
from benchmarks import andes_misti_geometry as geo
from benchmarks import andes_misti_local as local


SRC, OUT = geo.SRC, geo.OUT.parent
SLUG = "misti-sacarosa"
INPUT = geo.ROOT/"data/inputs"
PLAN = "1774b17ebd51fbb542a4d85fb2f5ad8e9e7a172a1d4186a7e29e45a7bcdbdf8d"
H23 = "Harpel et al. (2023), https://doi.org/10.1007/s00445-023-01654-z"
C100 = "Cueva Sandoval & Mariño Salazar (2025), INGEMMET C100, https://hdl.handle.net/20.500.12544/5309"
EARLY = {
    "C2": "Cuno et al. (2018), XIX Congreso, Fig. 1, https://hdl.handle.net/20.500.12544/4257",
    "C4": "Cuno et al. (2018), Foro, p. 103 Fig. 6 upper right, https://hdl.handle.net/20.500.12544/1627",
}
DEFINITION = ("Misti, Sacarosa (38.5–32.4 ka cal BP). Preserved western bulk fallout, both layers. "
              "Provisional correction of longitude labels and alignment against terrain. "
              "Three additional western logs, possible revisits. Published minima fitted at their endpoints.")
REGISTRATION = "east-fixed ticks and GLO-30 shift (0, -40 m)"
PAIRS = (("H04", "H05"), ("H27", "H28"), ("H32", "H33"))
NOTES = {
    "H04": "Touching H05. Upper symbol. Near L01-2. Check individual placement and possible repeats.",
    "H05": "Touching H04. Lower symbol. Near L01-2. Check individual placement and possible repeats.",
    "H11": "Plotted 83 retained. Earlier photograph with a dated substrate is nearer H15 by age linkage.",
    "H12": "75 by the contour. Unattached >38 nearby. Check omission or substitution in a separate edition.",
    "H13": "No additional resolved dot for >38. An alternative attachment to H12 is possible.",
    "H15": "87 retained. Compare the earlier 83 cm photograph and Table 5 MI16-133.",
    "H19": "Westernmost H23 point. No identification with the earlier P31.",
    "H22": "Near a separate minimum H23.", "H23": "Near H22. Independent resolved b dot.",
    "H25": "On a contour. Paired with c. H26 has a separate dot and the same reading.",
    "H26": "Near H25. Both b dots have the same reading and distinct paired c marks.",
    "H27": "Touching H28. Upper mark. Near L07-0 in the nominal frame.",
    "H28": "Touching H27. Lower mark. Near L07-0.",
    "H31": "Upper member of a close group. H32 and H33 below.",
    "H32": "Near H33. Left mark in the lower pair.", "H33": "Near H32. Right mark in the lower pair.",
    "H38": "On contour. Near L08-0 and the MI17 date group.",
}
WEST = ("L01-2", "L07-0", "L08-0")
EAST = ("L12-0", "L13-0")
CAVEATS = {
    "L01-2": "Use 021D, supported by C-04 and 012B. Copied log 2 header. Composite section near H04 and H05.",
    "L06-0": "No named layer in the log. Pastores ravine maximum cannot be assigned here.",
    "L07-0": "No bed code. Header agrees with C-06 and other 020 assays. Near two H23 minima.",
    "L08-0": "101 printed total. Parts give 94 cm. Keep the discrepancy. Near H38 and the MI17 ages.",
    "L12-0": "038C, local Sacaroso SE alias. No confirmed correlation to the west.",
    "L13-0": "041C, unassayed here. Alteration. No confirmed correlation to the west.",
}


def coordinates(key):
    """All H23 placements. Keep dated outcrops and measured locations distinct."""
    if key == "terrain":
        delta = local.primary_shifts("GLO30")["b"]
        if delta != (0, -40):
            raise ValueError("Changed terrain selection")
        return cross.marker_locations(shift=delta)
    if key not in ("east", "literal"):
        raise ValueError("Invalid position")
    return cross.marker_locations(key)


def literal(value):
    if not value or not value.removeprefix(">").isdecimal():
        raise ValueError("Unrecognised thickness field")
    number = int(value.removeprefix(">"))
    if number <= 0:
        raise ValueError("Nonpositive thickness")
    return ("lower_limit" if value.startswith(">") else "measurement"), str(number)


def record(key, name, point, reference, profile, decision, why, *, reading="", value="",
           link="", original="", panel="", layer="", archive=""):
    lon, lat = ("", "") if point is None else tuple(f"{x:.9f}" for x in point)
    if decision == "fit":
        kind, endpoint = literal(value)
        if not lon or not lat or archive:
            raise ValueError("Incomplete or repeated station")
    else:
        kind, endpoint = "", ""
    return dict(id=key, site=name, longitude=lon, latitude=lat,
                source_field=original or value, raw_cm=value, source_class=profile,
                locator=panel, layer=layer, reference=reference, decision=decision,
                inspection=why, reading=reading, kind=kind, endpoint_cm=endpoint,
                linked_record=link, archive=archive)


def h23_rows():
    points = coordinates("terrain")
    for r in local.labels():
        key = r["id"]
        px = f"Fig. 1b, native centre x={470+float(r['b_x']):g} y={float(r['b_y']):g}" if key in points else (
            "Fig. 1b, unattached label near H12 and H15")
        ref = f"{H23}, {px}, {key} ({REGISTRATION})."
        other = f"Fig. 1c size {r['c_label_cm']} cm" if r["c_x"] else ""
        why = NOTES.get(key, "Resolved thickness mark." if not r["note"]
                        else "Resolved mark. Check separation from adjacent contour.")
        yield record(key, key, points.get(key), ref, "Harpel 2023 map", "fit" if key in points else "unattached",
                     why, value=r["b_label_cm"], panel=px, reading=other,
                     layer="Sacarosa", link="H12?" if key == "H13" else "")


def c100_rows():
    headers = {r["log_no"]: r for r in geo.read(c100.SRC/"marks.csv")}
    positions = {r["alternative"]: r for r in geo.read(c100.OUT/"positions.csv") if r["datum"] == "WGS84"}
    for row in geo.read(c100.SRC/"sections.csv"):
        no = row["log_no"]
        tag = row["alternative"] or f"L{int(no):02d}-0"
        position, marker = positions[tag], headers[no]
        label = marker["name"]
        if (position["log_no"], position["map_id"]) != (no, marker["map_id"]) or row["map_id"] != marker["map_id"]:
            raise ValueError("Check grid to station link")
        ref = f"{C100}, log {no} ({label}), Fig. 3.9 {marker['map_id']}"
        ref += (", 021D rock table 2 column 2 location, supersedes copied header."
                if tag == "L01-2" else ", log header position.")
        if tag in WEST:
            decision, archive = "fit", ""
        elif tag in EAST:
            decision, archive = "withhold", "attribution_uncertain"
        elif tag == "L06-0":
            decision, archive = "no_transfer", "unresolved_horizon"
        else:
            decision, archive = "no_named_match", ""
        point = float(position["longitude"]), float(position["latitude"])
        yield record(tag, label, point, ref, "INGEMMET C100", decision,
                     CAVEATS.get(tag, "No named bed. Position for review only. No absence inferred."),
                     value=row["total_cm"], original=row["parts_top_down_cm"], reading=row["role"],
                     layer=row["layer"], panel=f"annex log {no}", archive=archive)


def earlier_rows():
    # A match is a proximity control in the nominal frame only. The old maps
    # can have several overlapping symbols. No old thickness is transferred.
    data = geo.read(local.OUT/"older-matches.csv")
    for r in data:
        if (r["case"], r["zone"], r["datum"], r["limit_m"]) != ("east", "18", "WGS84", "150"):
            continue
        key, group, link = r["source"], r["group"], r["assigned"]
        archive = "occurrence_only" if not link and key == "C2" else ""
        why = "Blue group. Nominal match within 150 m is not a field identifier."
        if group == "P17":
            why = "Near label >45 in later map, no attachment. No thickness transferred."
        if group == "P31":
            why = "Far western group. Distances reported with the 18–20 cm range disagree. No direct section link."
        if not link and key == "C4":
            why += " Same candidate group as C2. No added site."
            link = f"C2-{group}"
        yield record(f"{key}-{group}", group, (float(r["lon"]), float(r["lat"])), EARLY[key],
                     "Cuno 2018", "occurrence", why, original="blue symbol", link=link,
                     panel=key, layer="Sacarosa", archive=archive)


def dated_rows():
    for r in geo.read(SRC/"dated.csv"):
        key = r["sample"]
        link = {"1": "H38?", "2": "L06-0?", "3": "H15?"}[r["group"]]
        why = {
            "1": "One complex outcrop. Three assays at two substrate horizons. No additional thickness.",
            "2": "Sacarosa basal humic sample. Pastores. No nearby thickness mark securely linked.",
            "3": "Basal charcoal. Possible association with an earlier 83 cm photo and a later 87 cm label.",
        }[r["group"]]
        yield record(key, key, (float(r["longitude"]), float(r["latitude"])), f"{H23}, Table 5, ESM 1.",
                     "Harpel 2023 dated substrates", "age_only", why,
                     original=f"{r['bp']} +/- {r['sd']} BP ({r['material']})", reading=r["lab"],
                     link=link, layer=r["layer"], archive="occurrence_only" if key == "MI15-23" else "")


def ledger():
    if geo.digest(SRC/"EDITION.md") != PLAN:
        raise ValueError("Check prefit study identity")
    rows = [*h23_rows(), *c100_rows(), *earlier_rows(), *dated_rows()]
    counts = Counter(r["decision"] for r in rows)
    if counts != dict(fit=40, unattached=1, withhold=2, no_transfer=1,
                      no_named_match=14, occurrence=61, age_only=5) or len(set(r["id"] for r in rows)) != 124:
        raise ValueError("Review source roster")
    return rows


def reported(rows):
    for r in rows:
        if r["decision"] != "fit":
            continue
        lower = r["kind"] == "lower_limit"
        if literal(r["raw_cm"]) != (r["kind"], r["endpoint_cm"]):
            raise ValueError("Check measurement sign")
        yield {"EvidenceID": r["id"], "Site": r["site"], "Lon": r["longitude"], "Lat": r["latitude"],
               "Thickness": "" if lower else r["endpoint_cm"],
               "Vent Lon": f"{geo.VENT[0]:.9f}", "Vent Lat": f"{geo.VENT[1]:.9f}",
               "Kind": r["kind"], "Limit_cm": r["endpoint_cm"] if lower else "",
               "Lower_cm": "", "Upper_cm": "", "Reference": r["reference"]}


def fitting(rows):
    for r in rows:
        endpoint = r["Limit_cm"]
        if r["Kind"] not in ("measurement", "lower_limit") or (
                bool(endpoint) != (r["Kind"] == "lower_limit") or bool(endpoint) == bool(r["Thickness"])):
            raise ValueError("Unexpected evidence type")
        yield {**r, "Kind": "measurement", "Thickness": endpoint or r["Thickness"], "Limit_cm": "",
               "Reported_lower_limit_cm": endpoint}


def archive(rows):
    sites = [dict(id=r["id"], name=r["site"], longitude=float(r["longitude"]),
                  latitude=float(r["latitude"]), reading=r["archive"], confidence=r["source_class"],
                  reference=r["reference"], inspection=r["inspection"]) for r in rows if r["archive"]]
    if len(sites) != 6:
        raise ValueError("Review unresolved location groups")
    return {"schema": "tephra-archive-evidence-v1", "sites": sites, "scenarios": []}


def cases(base):
    """Use the registered edition choices. Never attach the eastern thicknesses."""
    def without(names):
        if set(names).difference(r["EvidenceID"] for r in base):
            raise ValueError("Unknown omission")
        return [r for r in base if r["EvidenceID"] not in names]

    def replace(values, rationale):
        data = []
        for r in base:
            key = r["EvidenceID"]
            if key in values:
                kind, number = literal(values[key])
                r = {**r, "Kind": kind, "Thickness": number if kind == "measurement" else "",
                     "Limit_cm": number if kind == "lower_limit" else "",
                     "Reference": r["Reference"]+" Diagnostic substitution. "+rationale}
            data.append(r)
        return data

    yield "principal", base
    yield "without-c100", without(WEST)
    yield "without-charcani", without({"L01-2"})
    yield "without-cementerio", without({"L08-0"})
    yield "cementerio-sum", replace({"L08-0": "94"}, "4 + 60 + 20 + 10 cm in log 8.")
    yield "prefer-c100", without({"H04", "H05", "H27", "H28", "H38"})
    yield "without-h12", without({"H12"})
    yield "h12-conflict", replace({"H12": ">38"}, "Unattached H13 reading instead of H12.")
    yield "without-pairs", without({k for pair in PAIRS for k in pair})
    labels = {r["id"]: r["b_label_cm"] for r in local.labels()}
    swaps = {a: labels[b] for pair in PAIRS for a, b in (pair, pair[::-1])}
    yield "swap-pairs", replace(swaps, "Within-pair labels exchanged.")
    yield "pairs-first", without({pair[1] for pair in PAIRS})
    yield "pairs-second", without({pair[0] for pair in PAIRS})
    yield "h15-early", replace({"H15": "83"}, "Possible earlier exposure. "+EARLY["C2"].replace(
        "Fig. 1", "Fig. 2A")+".")
    yield "without-minima", [r for r in base if r["Kind"] != "lower_limit"]
    yield "without-h19", without({"H19"})
    yield "without-west", without({"H19", "H25", "H26", "H34", "H37"})
    for key, label in (("east", "east-fixed unshifted"), ("literal", "literal graticule, inconsistent scale")):
        points = coordinates(key)
        yield key, [dict(r, Lon=f"{points[k][0]:.9f}", Lat=f"{points[k][1]:.9f}",
                         Reference=r["Reference"].replace(REGISTRATION, label)) if (k := r["EvidenceID"]) in points
                    else r for r in base]


def points(rows):
    return {r["EvidenceID"]: (float(r["Lon"]), float(r["Lat"])) for r in rows}


def support(data):
    values = []
    for name, (lon, lat) in data.items():
        az, _, distance = geo.GEO.inv(*geo.VENT, lon, lat)
        values.append((az % 360, name, distance))
    values.sort()
    arcs = [((b[0]-a[0]) % 360, a, b) for a, b in zip(values, values[1:]+values[:1], strict=True)]
    empty, start, end = max(arcs)
    ranked = sorted(values, key=lambda r: r[2])
    closest, furthest = ranked[0], ranked[-1]
    return dict(nearest=closest[1], min_km=round(closest[2]/1000, 6),
                furthest=furthest[1], max_km=round(furthest[2]/1000, 6),
                before_gap=start[1], start_deg=round(start[0], 5),
                after_gap=end[1], end_deg=round(end[0], 5),
                empty_arc_deg=round(empty, 5), covered_arc_deg=round(360-empty, 5))


def near(geometry, data):
    for (first, a), (last, b) in combinations(data.items(), 2):
        d = geo.GEO.inv(*a, *b)[2]
        if d <= 300:
            if (first, last) in PAIRS:
                relation = "Harpel touching pair"
            elif first.startswith("H") and last.startswith("H"):
                relation = "Harpel distinct dots"
            else:
                relation = "C100 possible repeated outcrop"
            yield dict(geometry=geometry, first=first, second=last, distance_m=round(d, 3),
                       within_75=int(d <= 75), within_150=int(d <= 150), relation=relation)


def lengths(data):
    for key, (lon, lat) in data.items():
        az, _, d = geo.GEO.inv(*geo.VENT, lon, lat)
        yield dict(id=key, distance_km=round(d/1000, 6), bearing_deg=round(az % 360, 5))


def locations():
    """Record three placements of every resolved mark. Tick span uses map grid units."""
    groups = {k: coordinates(k) for k in ("literal", "east", "terrain")}
    for label in local.labels():
        key = label["id"]
        if key not in groups["terrain"]:
            continue
        x, y = float(label["b_x"]), float(label["b_y"])
        pt = dict(id=key, native_x=x+470, native_y=y)
        for variant, group in groups.items():
            lon, lat = group[key]
            pt[f"{variant}_lon"], pt[f"{variant}_lat"] = f"{lon:.9f}", f"{lat:.9f}"
        # Use the nominal graticule for the interpolation vs extrapolation test.
        lon, lat = groups["east"][key]
        pt["outside_lon_ticks"] = int(not -71.6 <= lon <= -71.4)
        pt["outside_lat_ticks"] = int(not -16.4 <= lat <= -16.25)
        c = groups["terrain"][key]
        pt["translation_m"] = round(geo.GEO.inv(*groups["east"][key], *c)[2], 3)
        pt["from_literal_m"] = round(geo.GEO.inv(*groups["literal"][key], *c)[2], 3)
        yield pt


def edition(data):
    if len(data) != len(points(data)) or len(set(points(data).values())) != len(data):
        raise ValueError("Repeated ID or location")
    reports = geo.tab(data)
    return reports, geo.tab(list(fitting(data))) if any(r["Limit_cm"] for r in data) else reports


def build():
    candidates = ledger()
    base = list(reported(candidates))
    all_cases = dict(cases(base))
    reports, fits = edition(base)
    omitted = archive(candidates)
    coverage = []
    for name, data in all_cases.items():
        reports1, fits1 = edition(data)
        counts = Counter(r["Kind"] for r in data)
        coverage.append(dict(case=name, n=len(data), measurements=counts["measurement"],
                             minima=counts["lower_limit"], **support(points(data)),
                             reported_sha256=sha256(reports1).hexdigest(), fitting_sha256=sha256(fits1).hexdigest()))
    extra = {r["id"]: (float(r["longitude"]), float(r["latitude"]))
             for r in candidates if r["id"] in EAST}
    coverage.append(dict(case="geometry-only-east", n=len(base)+len(extra), measurements="", minima="",
                         **support(points(base) | extra), reported_sha256="", fitting_sha256=""))
    pairs = [r for name in ("principal", "east", "literal") for r in near(name, points(all_cases[name]))]
    files = {
        INPUT/f"{SLUG}-reported.csv": reports, INPUT/f"{SLUG}-fitting.csv": fits,
        OUT/"archive-sites.json": geo.encoded(omitted),
        OUT/"localities.csv": geo.tab(candidates), OUT/"probes.csv": geo.tab(list(lengths(points(base)))),
        OUT/"positions.csv": geo.tab(list(locations())), OUT/"coverage.csv": geo.tab(coverage),
        OUT/"near-pairs.csv": geo.tab(pairs),
    }
    sources = [SRC/name for name in ("EDITION.md", "POSITION.md", "LOCATIONS.md", "labels.csv",
                                     "graticule.csv", "geometry-sources.csv", "documents.csv",
                                     "earlier-grid.csv", "cuno-points.csv", "dated.csv")]
    sources += [c100.SRC/name for name in ("publications.csv", "sections.csv", "PLAN.md", "marks.csv")]
    sources += [c100.OUT/"stations.json", c100.OUT/"positions.csv",
                local.OUT/"older-matches.csv", geo.OUT/"GLO30-scores.csv"]
    checks = dict(cases=dict(principal=dict(definition=DEFINITION, sha256=sha256(reports).hexdigest())),
                  fitting_sha256=sha256(fits).hexdigest(), rows_reviewed=len(candidates), rows_fitted=len(base),
                  vent_lonlat=list(geo.VENT), distinct_fitted_coordinates=len(set(points(base).values())),
                  reported_events=dict(Counter(r["Kind"] for r in base)), archive_records=len(omitted["sites"]),
                  source_sha256={str(p.relative_to(geo.ROOT/"data")): geo.digest(p) for p in sources},
                  output_sha256={p.name: sha256(b).hexdigest() for p, b in files.items()})
    if (checks["rows_fitted"] != 40 or checks["reported_events"] != dict(measurement=28, lower_limit=12)
            or set(points(base)).intersection(r["id"] for r in omitted["sites"])):
        raise ValueError("Unexpected site counts")
    files[OUT/"provenance.json"] = geo.encoded(checks)
    return files, all_cases


def run(*, write=False, alternatives=None):
    # Offline archive and location replays before using their results.
    c100.run()
    cross.run()
    files, all_cases = build()
    for path, data in files.items():
        geo.write_or_check(path, data, write)
    if alternatives is not None:
        alternatives.mkdir(parents=True, exist_ok=False)
        for label, data in all_cases.items():
            for role, blob in zip(("reported", "fitting"), edition(data), strict=True):
                (alternatives/f"{label}-{role}.csv").write_bytes(blob)
    return all_cases


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--alternatives", type=Path, help="Export diagnostics to a new scratch directory")
    run(**vars(cli.parse_args()))
