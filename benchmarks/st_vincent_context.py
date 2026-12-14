"""Independent April 2021 timing, occurrence and precipitation checks for St Vincent."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import shapely as sh

from benchmarks.st_vincent_crater import LL, XY
from benchmarks.st_vincent_panels import survey
from benchmarks.st_vincent_sources import AUDIT, csv_rows, json_bytes, upstream

CODES = ("TVSA", "TVSV", "TVSB", "TVSC", "TVSM", "TVSU", "TGPY", "TGPZ", "TLPL", "TLPC",
         "TFFF", "TTPP", "TTCP", "TDPD", "TDCF", "TFFR", "TBPB")
ARGYLE = (-61.149, 13.160)


def records(inputs, name):
    return list(csv.DictReader(io.StringIO(inputs[name].decode("utf-8-sig"))))


def weather(inputs):
    rows = records(inputs, "caribbean-metar.csv")
    observations = {(r["station"], r["valid"]) for r in rows}
    if len(observations) != len(rows) or len(rows) != 4048 or set(x[0] for x in observations) - set(CODES):
        raise ValueError("Check the regional station sample")
    inventory, timing = [], []
    for code in CODES:
        station = sorted((r for r in rows if r["station"] == code), key=lambda r: r["valid"])
        seen, remark = [], []
        for r in station:
            tokens = r["wxcodes"].split()
            present = "VA" in tokens
            noted = "VA" in r["metar"].partition(" RMK ")[2].split()
            if present:
                seen.append(r["valid"])
            if noted:
                remark.append(r["valid"])
            if present or noted or (code == "TBPB" and "2021-04-12 06" <= r["valid"] < "2021-04-12 16"):
                timing.append(dict(station=code, UTC=r["valid"], present_weather=r["wxcodes"],
                                   ash_code="VA" if present else "",
                                   ash_remark=" ".join(r["metar"].partition(" RMK ")[2].split())
                                   if noted else ""))
        inventory.append(dict(station=code, n=len(station),
                              first_UTC=station[0]["valid"] if station else "",
                              last_UTC=station[-1]["valid"] if station else "",
                              n_VA=len(seen), first_VA_UTC=seen[0] if seen else "",
                              last_VA_UTC=seen[-1] if seen else "", n_remarks_VA=len(remark)))
    if sum(r["n_VA"] for r in inventory) != 62:
        raise ValueError("Check METAR code parsing")
    return inventory, sorted(timing, key=lambda x: (x["UTC"], x["station"]))


def rain(inputs):
    """Preserve apparent contradictions and nonstandard accumulation flags."""
    daily, = (r for r in records(inputs, "grantley-adams.csv") if (r["YEAR"], r["MONTH"]) == ("2021", "4"))
    hourly = records(inputs, "grant-isd2-real.csv")
    result = []
    for r in records(inputs, "grant-gsod-real.csv"):
        date = r["DATE"]
        if not "2021-04-08" <= date <= "2021-04-14":
            continue
        pairs = []
        for t in hourly:
            if not t["DATE"].startswith(date):
                continue
            for field in ("AA1", "AA2", "AA3", "AA4"):
                s = t.get(field)
                if s and s.split(",")[1] != "9999":
                    pairs.append(f"{t['DATE'][11:16]} {field}={s}")
        result.append(dict(date=date, figshare_DLY=daily[f"D{int(date[-2:])}DLY"],
                           GSOD_PRCP_inch=r["PRCP"].strip(), GSOD_flag=r["PRCP_ATTRIBUTES"].strip(),
                           GSOD_FRSHTT=r["FRSHTT"], ISD_nonmissing_AA=" / ".join(pairs)))
    return result


def features(inputs, name, layer):
    with ZipFile(io.BytesIO(inputs[name])) as z:
        filename, = [v for v in z.namelist() if f"_{layer}_" in v and v.endswith(".json")]
        data = json.loads(z.read(filename))
    if data["crs"]["properties"]["name"] != "urn:ogc:def:crs:OGC:1.3:CRS84":
        raise ValueError("Check EMSR509 coordinate system")
    return data["features"]


def project(feature, repairs=None):
    g = sh.geometry.shape(feature["geometry"])
    if not g.is_valid:
        # Both formats in GRA v2 have the same ring contact. Check linework
        # against an independent shell/hole reconstruction before using it.
        issue = sh.is_valid_reason(g)
        if repairs is None or not issue.startswith("Ring Self-intersection"):
            raise ValueError(f"Check event geometry, {issue}")
        fixed = sh.make_valid(g)
        other = sh.make_valid(g, method="structure", keep_collapsed=False)
        if abs(fixed.area - g.area) > 1e-11 or not fixed.equals(other):
            raise ValueError("Repaired geometry unresolved")
        repairs.append("Ring self-intersection. Linework and structure agree.")
        g = fixed
    return sh.transform(g, XY.transform, interleaved=False)


def event(inputs):
    """Use a named GIS footprint for the airport and inspect positive overlap separately."""
    airport, = [x for x in features(inputs, "tvsa-del4.zip", "transportationA")
                if x["properties"]["name"] == "Argyle International Airport"]
    surface = project(airport)
    e, n = surface.centroid.coords[0]
    lon, lat = LL.transform(e, n)
    if not surface.covers(sh.Point(e, n)) or (round(lon, 3), round(lat, 3)) != ARGYLE:
        raise ValueError("Re-evaluate the airfield location")
    site = (next(r for r in records(inputs, "caribbean-metar.csv") if r["station"] == "TVSA"))
    q = sh.Point(*XY.transform(float(site["lon"]), float(site["lat"])))
    metadata = dict(airport=dict(source="EMSR509 MONIT04 transportationA",
                                 centroid_lonlat=[round(lon, 6), round(lat, 6)],
                                 IEM_lonlat=[float(site["lon"]), float(site["lat"])],
                                 IEM_to_centroid_m=round(q.distance(surface.centroid), 1),
                                 IEM_to_footprint_m=round(q.distance(surface), 1)))
    rows = [dict(sample=s["sample"]) for s in survey()[:77]]
    for mode, name in (("MONIT04", "tvsa-del4.zip"), ("GRA", "tvsa-master.zip")):
        observed = features(inputs, name, "observedEventA")
        polygons = [x for x in observed if (x["properties"]["obj_desc"], x["properties"]["notation"])
                    == ("Ash fall", "Deposit")]
        repairs = []
        area = sh.union_all([project(f, repairs) for f in polygons])
        summary = Counter()
        for row, s in zip(rows, survey()[:77], strict=True):
            p = sh.Point(int(s["E_m"]), int(s["N_m"]))
            inside = area.covers(p)
            side = "inside" if inside else "outside"
            row[mode] = side
            row[mode + "_edge_m"] = f"{area.boundary.distance(p):.1f}"
            summary[side] += 1
        metadata[mode] = dict(n_ash_features=len(polygons), n_other_features=len(observed)-len(polygons),
                              reported_ha_sum=round(sum(f["properties"]["area"] for f in polygons), 3),
                              projected_union_ha=round(area.area / 1e4, 3), s1=dict(summary),
                              airport_centroid_inside=area.covers(surface.centroid), repairs=repairs)
    return metadata, rows


def build(inputs):
    coverage, ash = weather(inputs)
    metadata, footprint = event(inputs)
    return {"airport-coverage.csv": csv_rows(coverage), "airport-weather.csv": csv_rows(ash),
            "barbados-rain.csv": csv_rows(rain(inputs)), "emsr509-sites.csv": csv_rows(footprint),
            "emsr509-check.json": json_bytes(metadata)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--docs", action="store_true", help="Also check context and coast documentation")
    args = p.parse_args()
    groups = {"weather"}
    if args.docs:
        groups |= {"weather-doc", "coast-doc"}
    for name, data in build(upstream(args.cache, groups, args.fetch)).items():
        f = AUDIT / name
        if args.write:
            f.write_bytes(data)
        if f.read_bytes() != data:
            raise ValueError(f"Check {name}")
    print("Checked regional weather and airfield context")


if __name__ == "__main__":
    main()
