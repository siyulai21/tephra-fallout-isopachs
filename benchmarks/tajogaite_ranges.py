"""Check Ruggieri et al. (2023) Table 1. The ash samples have no bed depths.

Printed seconds normalised to decimal points. Coordinate order in the
source is latitude north, longitude west. Later steps use explicit labels.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.tajogaite_recording import AUDIT, GEOD, encode, read
from benchmarks.tajogaite_sources import SOURCE, VENT, check

PAPER = "88d441e0e957ad41df7d23848a82b939feb9bb8883552613347e5619775fd4aa"
# ID, date, N minutes:seconds, W minutes:seconds, printed km, source class, layer or qualifier.
SAMPLES = [
    ("IRB-1", "11-10", "39:52", "56:33", "9.07", "road", ""),
    ("IRB-2", "11-10", "38:35.93", "54:42.10", "5.25", "road", ""),
    ("IRB-3", "11-10", "38:35.93", "54:42.10", "5.25", "road", ""),
    ("IRB-4", "11-10", "38:7.30", "53:23.44", "3.06", "road", ""),
    ("IRB-5", "11-10", "38:23.33", "50:54.88", "3.37", "road", ""),
    ("PDG-01", "12-10", "38:48.19", "45:33.53", "11.3", "container", "lower"),
    ("PDG-02", "12-10", "38:48.19", "45:33.53", "11.3", "container", "upper"),
    ("PDG-03", "12-10", "44:22.31", "44:43.08", "18.3", "container", "wet"),
    ("PDG-04", "12-10", "48:22.81", "46:31.86", "23.1", "container", ""),
    ("PDG-05", "12-10", "41:45.16", "46:39.54", "12.6", "container", "wet"),
    ("PDG-09", "12-11", "37:22.88", "52:24.44", "1.00", "road", "lower"),
    ("PDG-10", "12-11", "37:22.88", "52:24.44", "1.00", "road", "upper"),
    ("PDG-14", "12-11", "37:36.90", "53:06.48", "2.08", "road", ""),
    ("PDG-15", "12-11", "39:31.84", "55:16.45", "7.08", "container", ""),
    ("PDG-16", "12-12", "29:23.55", "50:43.99", "14.1", "container", "upper"),
    ("PDG-17", "12-12", "29:23.55", "50:43.99", "14.1", "container", "lower"),
    ("PDG-18", "12-12", "48:22.81", "46:31.86", "23.1", "container", "wet"),
    ("PDG-26", "12-13", "35:54.24", "54:30.90", "4.33", "road", ""),
    ("EAP", "12-07", "39:0.87", "51:42.67", "3.96", "container", "during fallout"),
]


def position(north, west):
    def tail(v):
        if not re.fullmatch(r"[0-5]?\d:[0-5]?\d(?:\.\d+)?", v):
            raise ValueError(v)
        m, s = map(float, v.split(":"))
        return (m + s/60) / 60
    return -17 - tail(west), 28 + tail(north)


def build():
    if not any(r["sha256"] == PAPER and r["doi"] == "10.1016/j.scitotenv.2023.167103"
               for r in read(AUDIT / "literature.csv")):
        raise ValueError("Inspect Table 1 again")
    original = position("36:54.17", "52:07.00")
    vents = read(SOURCE / "emsr546-vents.csv")

    def xy(row):
        return float(row["longitude"]), float(row["latitude"])

    sites = read(AUDIT / "localities.csv")
    sets = {"zero": [r for r in sites if r["reading"] == "inspected_no_bed"],
            "total": [r for r in sites if r["kind"] == "measurement"]}
    if [len(v) for v in sets.values()] != [151, 262]:
        raise ValueError("Unexpected field inventory")
    rows, locations = [], {}
    for code, date, north, west, km, surface, note in SAMPLES:
        point = position(north, west)
        first = locations.setdefault(point, code)
        rec = dict(id=code, date="2021-"+date, source=surface, note=note, lat_28N_min_sec=north,
                   lon_17W_min_sec=west, longitude=f"{point[0]:.8f}", latitude=f"{point[1]:.8f}",
                   shared_coordinate=first if first != code else "", printed_km=km)
        for label, origin in (("first", original), ("effective", VENT)):
            d = GEOD.inv(*origin, *point)[2]
            rec[label+"_m"] = f"{d:.2f}"
            rec[label+"_residual_m"] = f"{d-1000*float(km):.2f}"
        for label, subset in sets.items():
            distance, key = min((GEOD.inv(*point, *xy(r))[2], r["id"]) for r in subset)
            rec[label+"_nearest"] = key
            rec[label+"_separation_m"] = f"{distance:.2f}"
        rows.append(rec)
    distinct = [r for r in rows if not r["shared_coordinate"]]
    if len(distinct) != len(locations) or len(locations) != 14:
        raise ValueError("Unexpected repetitions")
    az, _, separation = GEOD.inv(*VENT, *original)
    summary = dict(source_sha256=PAPER, first_lonlat=original, effective_lonlat=list(VENT),
                   distance_m=round(separation, 1), bearing_from_effective=round(az % 360, 1),
                   first_to_emsr546_m={v["ogr_fid"]: round(GEOD.inv(*original, *xy(v))[2], 1) for v in vents},
                   distinct_coordinates=len(distinct))
    for key in ("first", "effective"):
        residuals = np.array([float(r[key+"_residual_m"]) for r in distinct])
        summary[key+"_median_abs_residual_m"] = round(float(np.median(abs(residuals))), 1)
        summary[key+"_max_abs_residual_m"] = round(float(max(abs(residuals))), 1)
    return {AUDIT / "ruggieri-samples.csv": encode(rows),
            AUDIT / "ruggieri-ranges.json": (json.dumps(summary, indent=2)+"\n").encode()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, help="Local PDF from Zenodo 18998633")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.paper:
        check(args.paper, PAPER)
    for path, data in build().items():
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"Sample check changed for {path.name}")
        else:
            path.write_bytes(data)
