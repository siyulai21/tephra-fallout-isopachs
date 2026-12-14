"""Timing and location checks for independent descriptions of the May 18 event.

The time series consist of chemistry and eyewitness observations. Neither gives
a collection-area-calibrated mass or thickness per elapsed time.
"""
from datetime import datetime, timedelta, timezone

from pyproj import Transformer

from benchmarks.european_airfall import read_csv
from benchmarks.helens_observers import GEOD, nearest, point

PDT = timezone(timedelta(hours=-7))
START = datetime(1980, 5, 18, 8, 32, tzinfo=PDT)


def clock(time, day):
    if not time:
        if day:
            raise ValueError("Day entered for missing observation")
        return None
    return START.replace(day=int(day), hour=int(time[:2]), minute=int(time[2:]))


def times(row):
    result = {}
    for field, day in [("start", 18 if row["start_pdt"] else ""), ("end", row["end_day"])]:
        stamp = clock(row[field+"_pdt"], day)
        result[field+"_utc"] = stamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ") if stamp else ""
        result[field+"_min_after_0832"] = int((stamp-START).total_seconds()/60) if stamp else ""
    if result["end_utc"] and result["start_utc"] >= result["end_utc"]:
        raise ValueError("Invalid time window")
    return result


def location(r, vent, positions):
    sample = -float(r["lon_w"]), float(r["lat_n"])
    az, _, dist = GEOD.inv(*vent, *sample)
    gap, site = nearest(sample, positions)
    fields = dict(azimuth_deg=f"{az%360:.2f}", distance_km=f"{dist/1000:.3f}",
                  closest_fit=site, separation_m=f"{gap:.1f}")
    return sample, fields


def tables(source, vent, survey):
    positions = {r["id"]: point(r) for r in survey if r["kind"]}
    transforms = {z: Transformer.from_crs(32600+z, 4326, always_xy=True) for z in range(10, 13)}
    observations = []
    for row in read_csv(source / "durant-chronology.csv"):
        sample, fields = location(row, vent, positions)
        distances = {}
        for zone, t in transforms.items():
            latlon = t.transform(float(row["easting_m"]), float(row["northing_m"]))
            distances[zone] = GEOD.inv(*sample, *latlon)[2]
        best = min(distances, key=distances.get)
        observations.append(dict(**row, **fields, **times(row),
                                 stated_zone_error_m=f"{distances[int(row['zone'])]:.1f}",
                                 closest_zone=best, closest_zone_error_m=f"{distances[best]:.1f}"))
    aliquots = []
    windows = {}
    for row in read_csv(source / "time-aliquots.csv"):
        _, fields = location(row, vent, positions)
        idx = row["sample"]
        event = row["split"] or idx
        window = times(row)
        if row["split"] and windows.get(event) != window:
            raise ValueError("Analytical split differs from original sampling interval")
        if event == idx and event in windows:
            raise ValueError("Repeated observation without split designation")
        windows[event] = window
        conflicts = [species for species in ("si", "ti", "fe")
                     if float(row[species+"_table3"]) != float(row[species+"_appendixA"])]
        aliquots.append(dict(**row, **fields, **window, event=event, differences=" ".join(conflicts)))
    return observations, aliquots
