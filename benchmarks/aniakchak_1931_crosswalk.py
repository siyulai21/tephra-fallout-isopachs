"""Cross-check 1931 positions without promoting specimen records into bed depths."""
from collections import defaultdict
import re
from statistics import median

from benchmarks import aniakchak_1931_geodesy as geo
from benchmarks.aniakchak_1931_sources import CHECKS
from benchmarks.european_airfall import json_bytes, read_csv


def coords(r):
    return float(r["long_nad83"]), float(r["lat_nad83"])


def mp_site(station, survey):
    if station.startswith("Aniakchak_Site_"):
        return station.removeprefix("Aniakchak_Site_").lstrip("0")
    if station.startswith("Aniakchak_AC-"):
        return station.removeprefix("Aniakchak_")
    if station == "ANI-41-01":
        return "41-BB"
    return station if station in survey else ""


def pp_site(sample):
    if sample.startswith("ANI-41-01"):
        return "41-BB"
    m = re.fullmatch(r"RNANI-0?(\d+)[A-Z]?", sample)
    if not m:
        return ""
    return "73" if m[1] == "77" else m[1]


def compare(k, ext, survey, points):
    def gap(xy):
        return f"{geo.distance(xy, coords(ext)):.2f}"

    return dict(site=k, raw_distance_m=gap(geo.raw(survey[k])) if k else "",
                raw_as_nad27_distance_m=gap(geo.modern(geo.raw(survey[k]))) if k else "",
                adopted_distance_m=gap(points[k]) if k else "")


def mp164(survey, points):
    samples = read_csv(CHECKS / "mp164-samples.csv")
    station_groups = defaultdict(list)
    for row in samples:
        station_groups[row["stationid"]].append(row)
    live = {r["stationid"]: r for r in read_csv(CHECKS / "avo-samples.csv")}
    if not live.keys() <= station_groups.keys():
        raise ValueError("Review live AVO station references")
    for station, rows in sorted(station_groups.items()):
        k = mp_site(station, survey)
        names = [r["sampleid"] for r in rows]
        r = rows[0]
        if len(set(coords(s) for s in rows)) != 1:
            raise ValueError("Mixed record")
        a = live.get(station)
        if a and a["sampleid"] not in names:
            raise ValueError("Live sample ID and archive group disagree")
        yield dict(stationid=station, n_samples=len(rows), **compare(k, r, survey, points),
                   long_nad83=r["long_nad83"], lat_nad83=r["lat_nad83"],
                   live_sample_ref=a["sample_ref"] if a else "",
                   live_archive_distance_m=f"{geo.distance(coords(r), coords(a)):.2f}" if a else "")


def pp1810(survey, points):
    for r in read_csv(CHECKS/"pp1810-b1.csv"):
        k = pp_site(r["sampleid"])
        match = ""
        if k:
            same = [f"{v:.5f}" for v in coords(r)] == [f"{v:.5f}" for v in geo.raw(survey[k])]
            match = "yes" if same else "no"
        yield dict(worksheet_row=r["worksheet_row"], sampleid=r["sampleid"],
                   **compare(k, r, survey, points), equal_after_rounding=match)


def pr126(survey, points):
    # Identify a coherent July 13 itinerary. Skip Browne station 023 which
    # lies far from the other stops. No automatic one-to-one pit assumption.
    paired = {"02ANBLB0"+str(i): str(k) for i, k in zip((21, 22, 24, 25, 26, 27, 28, 29), range(46, 54))}
    paired.update({"02ANBLB030": "NA02-7", "02ANBLB032": "NA02-8", "02ANBLB078": "82"})
    for r in read_csv(CHECKS/"pr126-survey.csv"):
        station = r["stationid"]
        k = paired.get(station, "")
        d, nearest = min((geo.distance(coords(r), v), name) for name, v in points.items())
        yield dict(appendix=r["appendix"], stationid=station, date=r["date"],
                   **compare(k, r, survey, points), nearest_site=nearest,
                   nearest_distance_m=f"{d:.2f}")


def terrain(survey, points, t1):
    results = []
    seen = set()
    for r in read_csv(CHECKS / "terrain.csv"):
        k = r["site"]
        pos = points[k] if k != "41-BB" else geo.raw(survey[k])
        if geo.distance(pos, geo.raw(r)) > .01 or r["field_elevation_m"] != survey[k]["elevation_m"]:
            raise ValueError(f"Refresh terrain heights for {k}")
        role = "direct"
        if k in ("52", "66"):
            role = "reconstructed"
        elif pos in seen:
            role = "same coordinates"
        elif k == "41-BB":
            role = "separate datum"
        seen.add(pos)
        h = float(r["field_elevation_m"])
        a = float(r["direct_terrain_m"]) - h
        b = float(r["transformed_terrain_m"]) - h
        results.append(dict(site=k, surveyor=geo.surveyor(k), t1="yes" if k in t1 else "no",
                            role=role, direct_minus_field_m=f"{a:.1f}",
                            transformed_minus_field_m=f"{b:.1f}"))
    groups = []
    tests = {"all elevated": lambda r: True, "distinct direct": lambda r: r["role"] == "direct",
             "distinct direct T1": lambda r: r["role"] == "direct" and r["t1"] == "yes"}
    for who in ("Nicholson", "Gardner", "Neal", "Browne"):
        tests[who] = lambda r, w=who: r["surveyor"] == w and r["role"] == "direct"
    for name, select in tests.items():
        xy = [[float(r[k+"_minus_field_m"]) for k in ("direct", "transformed")] for r in results if select(r)]
        if not xy:
            continue
        a, b = zip(*xy)
        groups.append(dict(selection=name, n=len(xy), smaller_abs_direct=sum(abs(x) < abs(y) for x, y in xy),
                           tied_abs=sum(abs(x) == abs(y) for x, y in xy),
                           median_direct_m=f"{median(a):.2f}", median_transformed_m=f"{median(b):.2f}",
                           median_abs_direct_m=f"{median(map(abs, a)):.2f}",
                           median_abs_transformed_m=f"{median(map(abs, b)):.2f}"))
    return results, groups


def build(survey, marks, plates, points, t1, vent):
    s, detail = geo.registration(plates, marks, points)
    field, holdouts, predictions = geo.assess_field_registration(survey, marks, plates)
    heights, groups = terrain(survey, points, t1)
    tick_errors = [r for plate in plates.values() for r in plate.tick_residuals()]
    rdf, = read_csv(CHECKS / "rdf-2025-2.csv")
    if (float(rdf["Volc_long_lat_nad83"]), float(rdf["Volc_lat_nad83"])) != geo.AVO:
        raise ValueError("AVO reference changed")
    return {geo.AUDIT/name: geo.table(rows) for name, rows in {
        "registration.csv": s, "map-comparison.csv": detail, "tick-residuals.csv": tick_errors,
        "registration-tests.csv": holdouts, "registration-stability.csv": predictions,
        "nearby.csv": geo.neighbors(points, t1), "mp164-positions.csv": mp164(survey, points),
        "pp1810-positions.csv": pp1810(survey, points), "pr126-positions.csv": pr126(survey, points),
        "elevation-differences.csv": heights, "elevation-summary.csv": groups
    }.items()} | {geo.AUDIT/"vent.json": json_bytes(vent),
                   geo.AUDIT/"field-registration.json": json_bytes(field)}
