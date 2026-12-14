"""Audit Redoubt 2009 sample support, field chronology and repeated evidence.

No reconstruction, inferred bed thickness or signed survey is produced.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from itertools import combinations

import numpy as np
from pyproj import Transformer

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.redoubt_2009_sources import ROOT, GEOD, compare_or_write, distance, position, records

UNITS = {"mm": 1, "cm": 10, "in": 25.4}


def table(name):
    return read_csv(ROOT / (name + ".csv"))


def inventory():
    return {int(row["dbf"]): row for row in table("samples")}


def only(values):
    value, = set(values)
    return value


def ids(row):
    return tuple(map(int, row["dbf_rows"].split()))


def log_check(samples):
    """Classify all length-bearing notes. Keep repeated measurements and censoring separate."""
    readings = table("depths")
    assigned = Counter(n for r in readings + table("other-lengths") for n in ids(r))
    found = {n for n, row in samples.items() if row["length_hit"] == "1"}
    if set(assigned) != found or assigned - Counter(found) != Counter({12: 1, 13: 1}):
        raise ValueError("Unreviewed note or repeated row beyond the two-part JRS304")
    results = []
    for item in readings:
        group = [samples[i] for i in ids(item)]
        station = only(r["station"] for r in group)
        package = only(r["package"] for r in group)
        factor = UNITS[item["unit"]]
        a = float(item["first"])*factor
        b = float(item["second"] or item["first"])*factor
        if not 0 < a <= b:
            raise ValueError("Invalid reported dimensions")
        limit = item["qualifier"].startswith("maximum")
        loads = [r for r in group if r["mass_g_m2"]]
        if bool(loads) == (item["pairing"] == "none"):
            raise ValueError("Check sample pairing")
        for sample in loads or [None]:
            mass = sample["mass_g_m2"] if sample else ""
            low = high = ""
            if mass and item["pairing"] != "multiple":
                # A unit diagnostic only, even for icy or disturbed material.
                # (g/m²)/mm has units kg/m³. A depth maximum allows only
                # the lower ratio, conditional on a common footprint.
                low = round(float(mass)/b, 2)
                if not limit:
                    high = round(float(mass)/a, 2)
            results.append(dict(
                key=item["key"], station=station, package=package, support=item["support"],
                qualifier=item["qualifier"], first_mm=a, second_mm=b if item["second"] else "",
                loading_row=sample["dbf"] if sample else "", mass_g_m2=mass,
                pairing=item["pairing"], ratio_low=low, ratio_high=high,
            ))
    return results


def coverage(samples):
    """Keep package labels literal. Count rows, stations and unique printed locations."""
    groups = defaultdict(list)
    by_site = defaultdict(lambda: defaultdict(list))
    for n, row in samples.items():
        groups[row["package"]].append(row)
        if row["mass_g_m2"]:
            by_site[row["location"]][row["package"]].append(n)
    declared = {ids(r) for r in table("repeat-review")}
    actual = {tuple(g) for site in by_site.values() for g in site.values() if len(g) > 1}
    if actual != declared:
        raise ValueError("Unreviewed multi-sample location")
    depths = {n for r in table("depths") for n in ids(r)}
    counts = []
    for pkg, rows in list(groups.items()) + [("all", list(samples.values()))]:
        masses = [r for r in rows if r["mass_g_m2"]]
        lengths = [r for r in rows if int(r["dbf"]) in depths]
        counts.append(dict(
            package=pkg, samples=len(rows), stations=len({r["station"] for r in rows}),
            locations=len({r["location"] for r in rows}),
            final_unit_blank=sum(not r["final_unit"] for r in rows),
            loads=len(masses), load_locations=len({r["location"] for r in masses}),
            **{f"loads_{band}": sum(r["km_band"] == band for r in masses) for band in "ABCD"},
            notes=len(lengths), note_locations=len({r["location"] for r in lengths}),
        ))
    pairs = defaultdict(list)
    for site, packages in by_site.items():
        for key in combinations(sorted(packages), 2):
            pairs[key].append(site)
    overlaps = [dict(first=a, second=b, count=len(sites),
                     locations=" ".join(sorted(sites, key=int)))
                for (a, b), sites in sorted(pairs.items())]
    return counts, overlaps


def sensor_check():
    controls = {r["station"]: r for r in table("station-controls")}
    active = [r for r in table("seismic-table") if r["epoch"] == "active"]
    if set(controls) != {r["station"] for r in active}:
        raise ValueError("Review station dates")
    results = []
    for row in active:
        key = row["station"]
        channel = controls[key]
        nearest = min(controls, key=lambda k: distance(position(row), position(controls[k])))
        raw, dem = int(row["printed_ft"]), int(channel["dem_centre_m"])
        results.append(dict(
            station=key, channel_distance_m=round(distance(position(row), position(channel)), 1),
            closest_channel=nearest,
            closest_m=round(distance(position(row), position(controls[nearest])), 1),
            printed_ft=raw, channel_m=channel["elevation_m"], terrain_m=dem,
            abs_error_if_ft_m=round(abs(raw*.3048-dem), 1), abs_error_if_m_m=abs(raw-dem),
        ))
    return results


def references():
    result = {r["feature"]: position(r) for r in table("geographic-controls")}
    for row in table("anchors"):
        x, y = row["x"], row["y"]
        if row["reference"] == "WKID 102100":
            point = Transformer.from_crs(3857, 4326, always_xy=True).transform(float(x), float(y))
        elif row["reference"] == "W N degrees minutes":
            def dm(s):
                d, m = map(float, s.split())
                return d + m/60
            point = -dm(x), dm(y)
        elif row["reference"] == "unspecified":
            point = float(x), float(y)
        else:
            raise ValueError("Review map projection")
        result[row["id"]] = point
    result.update((r["station"], position(r)) for r in table("seismic-table") if r["epoch"] == "active")
    return result


def geography(samples):
    """Named controls and publication comparisons. Never choose a location by prediction."""
    points = references()
    summit = points["1413853"]
    positions = {int(r["location"]): position(r) for r in table("positions")}
    for n, sample in samples.items():
        site = int(sample["location"])
        if site in positions:
            points[f"row-{n}"] = positions[site]
    pairs = [("1413853", key, "summit") for key in sorted(points)
             if not key.startswith("row-") and key != "1413853"]
    pairs += [("1413853", f"row-{n}", "survey") for n in positions]
    pairs += [(key, f"row-{n}", "named-site") for key, nums in
              {"DFR": (22, 32, 398), "RDJH": (40, 79), "RSO": (31, 396), "RDWB": (24,)}.items()
              for n in nums]
    pairs += [("Young", f"row-{n}", "March-31") for n in positions
              if samples[n]["collection"] == "2009-03-31"]
    pairs += [(f"row-{a}", f"row-{b}", "traverse") for a, b in zip(
        [79, 87, 95, 103, 109, 117, 121, 123, 127, 131, 133],
        [87, 95, 103, 109, 117, 121, 123, 127, 131, 133, 137],
    )]
    pairs += [(a, b, "locality") for a, b in (
        ("Silver", "Ranger"), ("Silver", "1413990"), ("1866975", "US-3521"),
        ("US-3521", "US-12522"), ("row-69", "1414025"), ("row-69", "1414063"),
        ("row-69", "1413259"), ("row-70", "1421192"), ("Young", "1412930"),
        ("row-371", "row-374"), ("row-371", "row-376"),
    )]
    readings = []
    for a, b, check in pairs:
        bearing, _, d = GEOD.inv(*points[a], *points[b])
        readings.append(dict(check=check, anchor=a, target=b, metres=round(d, 1),
                             bearing_deg=round(bearing % 360, 2) if d else ""))
    aliases = []
    for archive in table("geodiva"):
        matched, = (n for n, s in samples.items() if s["at_num"] == archive["at_num"])
        gap = distance(position(archive), points[f"row-{matched}"])
        aliases.append(dict(mp164=archive["sample"], at_num=archive["at_num"], dbf=matched,
                            mp143=samples[matched]["sample"], gap_m=round(gap, 2)))
    young = points["Young"]
    rounding = max(distance(young, (young[0]+dx, young[1]+dy))
                   for dx in (-.005, .005) for dy in (-.005, .005))
    nearest = min((r for r in readings if r["check"] == "March-31"), key=lambda r: r["metres"])
    return readings, aliases, dict(
        reference_longitude=summit[0], reference_latitude=summit[1],
        young_corner_radius_m=round(rounding, 1),
        young_nearest_same_day=nearest["target"], young_gap_m=nearest["metres"],
    )


def chronology():
    clocks = {}
    previous = None
    for row in table("chronology"):
        akdt, utc = map(datetime.fromisoformat, [row["akdt"], row["utc"]])
        if utc-akdt != timedelta(hours=8) or (previous and previous >= akdt):
            raise ValueError("Check dates, AKDT offset and chronological order")
        if row["event"] != "reanalysis":
            clocks[int(row["event"])] = akdt
        previous = akdt
    if list(clocks) != list(range(20)):
        raise ValueError("Check event order")
    images = {r["image"]: r for r in table("photographs")}
    for claim in table("external"):
        if claim["source"] == "AVO" and claim["locator"] not in images:
            raise ValueError("Unlinked AVO claim")
    capture = {k: datetime.fromisoformat(v["camera_clock"])
               for k, v in images.items() if v["camera_clock"]}
    # Only the temporal comparisons, no attribution by nearest onset.
    return dict(
        camera_date_differs=[k for k, t in capture.items() if t.date().isoformat() != images[k]["page_date"]],
        hut_minutes_before_6_if_local={k: round((clocks[6]-capture[k]).total_seconds()/60, 1)
                                       for k in ("17002", "17003", "17029")},
        nikiski_minutes_after_17_if_local=round((capture["17521"]-clocks[17]).total_seconds()/60, 1),
        homer_camera_gap_s=int((capture["17923"]-capture["17922"]).total_seconds()),
        seldovia_camera_gap_s=int((capture["17927"]-capture["17930"]).total_seconds()),
        rdwb_camera_gap_s=int((capture["18284"]-capture["18283"]).total_seconds()),
    )


def strips():
    """Mean luminance in 64 x 8 pixel blocks, then a symmetric 5-block running mean."""
    rows = table("hut-strips")
    for x in sorted({int(r["x"]) for r in rows}):
        blocks = [r for r in rows if int(r["x"]) == x]
        y = np.array([int(r["y"]) for r in blocks]) - .5
        if not np.all(np.diff(y) == 8):
            raise ValueError("Check JPEG row spacing")
        light = np.array([int(r["sum_luma"]) for r in blocks]) / (64*8)
        yield x, y[2:-2], np.convolve(light, np.ones(5)/5, mode="valid")


def hut_widths():
    """Projection challenge on a single photograph, not a measurement of the original bed."""
    marks = table("hut-scale")
    if [int(r["cm"]) for r in marks] != list(range(8)):
        raise ValueError("Check the seven visible intervals")
    scale = (float(marks[-1]["x"])-float(marks[0]["x"]))/7
    output = []
    for x, y, light in strips():
        # Windows fixed in the native JPEG after visual examination. Choose
        # the separator above the lowest dark band and snow below it.
        peaks = np.flatnonzero((y >= 1510) & (y <= 1720))
        top = peaks[np.argmax(light[peaks])]
        dark = np.median(light[(y >= 1740) & (y <= 1990)])
        base = np.median(light[y >= 2190])
        if min(light[top], base) <= dark:
            raise ValueError("Review interbed visibility")
        for fraction in (.35, .50, .65):
            high = dark + fraction * (light[top]-dark)
            low = dark + fraction * (base-dark)
            # First crossing under the separator and final crossing into the
            # snow. The envelope deliberately includes any lighter material.
            upper = np.flatnonzero((y >= y[top]) & (light <= high))[0]
            lower = np.flatnonzero(light <= low)[-1]
            if not (0 < upper < lower < len(y)-1):
                raise ValueError("Check apparent contacts")
            a = np.interp(high, light[[upper, upper-1]], y[[upper, upper-1]])
            b = np.interp(low, light[[lower, lower+1]], y[[lower, lower+1]])
            output.append(dict(x=x, fraction=fraction, scale_px_cm=round(scale, 3),
                               upper_y=round(a, 1), lower_y=round(b, 1),
                               projected_cm=round((b-a)/scale, 2)))
    return output


def generate():
    samples = inventory()
    if sorted(samples) != list(range(1, 406)):
        raise ValueError("Missing source record")
    check = log_check(samples)
    counts, overlaps = coverage(samples)
    locations, aliases, info = geography(samples)
    info.update(chronology())
    return {
        "package-summary.csv": records(counts),
        "coincident-packages.csv": records(overlaps),
        "depth-check.csv": records(check),
        "control-check.csv": records(sensor_check()),
        "distances.csv": records(locations),
        "aliquots.csv": records(aliases),
        "hut-apparent.csv": records(hut_widths()),
        "comparisons.json": json_bytes(info),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    compare_or_write(generate(), args.verify)


if __name__ == "__main__":
    main()
