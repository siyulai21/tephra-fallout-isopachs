"""Test archival placements at Crater Peak without changing the field inventory."""
import argparse
from itertools import permutations
import json
from math import asin, atan2, ceil, cos, degrees, radians, sin

import numpy as np
from pyproj import Transformer

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.spurr_1992_archive_sources import ARCHIVE, records
from benchmarks.spurr_1992_geodesy import GEOD, align, distance, elevation, gazetteer, modern, modern_terrain

AUDIT = ARCHIVE.parent
NAD83 = Transformer.from_crs(3338, 4269, always_xy=True)
# Minima to a directional arc are distances to a reading of the prose only.
# Northeast and east are represented by full 45 degree compass sectors.
PHOTOS = {"S": (7200, 45), "A": (6400, 90)}
# Native mark sizes for a deterministic reading challenge, in pixels.
POINT_RADIUS, CRATER_RADIUS, SUMMIT_RADIUS = 7, 12, 6
BAR_END, ARROW_END = 1, 1


def cartesian(azimuth, radius):
    return radius * complex(sin(radians(azimuth)), cos(radians(azimuth)))


def azimuth(x):
    return degrees(atan2(x.real, x.imag)) % 360


def project(origin, point):
    direction, _, d = GEOD.inv(*origin, *point)
    return cartesian(direction, d)


def geographic(origin, point):
    return GEOD.fwd(*origin, azimuth(point), abs(point))[:2]


def arc_gap(x, month):
    """In the vent-centred plane, project to the nearest point on an arc."""
    r, central = PHOTOS[month]
    delta = (azimuth(x) - central + 180) % 360 - 180
    return abs(x - cartesian(central + min(22.5, max(-22.5, delta)), r))


def endpoint_transforms(pixels, origin, summit):
    """Measure the archive's implied registration separately from the printed bar."""
    rows = read_csv(ARCHIVE / "mp164-endpoints.csv")
    x = np.array([pixels[r["mark"]] for r in rows])
    y = np.array([project(origin, NAD83.transform(float(r["easting_m"]), float(r["northing_m"]),
                                                 errcheck=True)) for r in rows])
    source, peak = pixels["CP"], pixels["MS"]
    # Exhaust all one-to-one assignments as a diagnostic on the visual readings.
    def misfit(order):
        k, t = align(x, y[list(order)])
        return np.sqrt(np.mean(np.abs(k*x+t-y[list(order)])**2))
    ranked = sorted((misfit(order), order) for order in permutations(range(len(y))))
    if ranked[0][1] != tuple(range(6)):
        raise ValueError("Review manual endpoint assignments")
    k, t = align(x, y)
    design = np.column_stack([x.real, x.imag, np.ones(len(x))])

    def affine(mask):
        fit, _, rank, _ = np.linalg.lstsq(design[mask], y[mask], rcond=None)
        if rank != 3:
            raise ValueError("Rank-deficient controls")
        return fit

    cp = np.array([source.real, source.imag, 1])
    residuals = []
    for i, row in enumerate(rows):
        keep = np.arange(len(x)) != i
        a, b = align(x[keep], y[keep])
        other = np.array([r["month"] != row["month"] for r in rows])
        c, d = align(x[other], y[other])
        residuals.append(dict(
            mark=row["mark"], all_m=round(abs(k*x[i]+t-y[i]), 1),
            held_m=round(abs(a*x[i]+b-y[i]), 1),
            held_affine_m=round(abs(design[i] @ affine(keep)-y[i]), 1),
            held_pair_m=round(abs(c*x[i]+d-y[i]), 1),
            held_pair_crater_offset_m=round(abs(c*source+d), 1),
        ))
    crater = k*source+t
    diagnostics = dict(
        points=len(y), assignments=len(ranked),
        matched_rms_m=round(ranked[0][0], 1), runner_up_rms_m=round(ranked[1][0], 1),
        m_per_px=round(abs(k), 4), rotation_deg_ccw=round(np.angle(k, deg=True), 4),
        crater_east_m=round(crater.real, 1), crater_north_m=round(crater.imag, 1),
        crater_gap_m=round(abs(crater), 1), summit_gap_m=round(abs(k*peak+t-summit), 1),
        affine_crater_gap_m=round(abs(cp @ affine(slice(None))), 1),
    )
    return k, t, diagnostics, residuals


def placement_cases(pixels, crater, summit, archive):
    """Centres and whole-mark perturbation bounds. No error distribution assumed."""
    baseline = pixels["MS"] - pixels["CP"]
    bar = abs(pixels["5km"]-pixels["zero"])
    arrow = pixels["north"]-pixels["south"]
    direct = 5000/bar * 1j*abs(arrow)/arrow
    for mark in "JAS":
        z = pixels[mark] - pixels["CP"]
        for anchor, offset in (("vent", 0j), ("peak", crater)):
            for method in ("bar", "summits"):
                # For x = k*z, |dx| <= |k|max |dz| + |dk|max |z|.
                if method == "bar":
                    k = direct
                    max_k = 5000 / (bar-2*BAR_END)
                    theta = asin(2*ARROW_END/abs(arrow))
                    max_change = (max_k-abs(k)) + 2*abs(k)*sin(theta/2)
                else:
                    k = (summit-offset)/baseline
                    shift = CRATER_RADIUS + SUMMIT_RADIUS
                    max_k = abs(summit-offset) / (abs(baseline)-shift)
                    max_change = max_k * shift / abs(baseline)
                bound = max_k * (CRATER_RADIUS+POINT_RADIUS) + max_change*abs(z)
                yield mark, f"{anchor}-{method}", offset + k*z, ceil(bound)
        # A diagnostic of the archive coordinates, never an adopted location.
        k, t = archive
        yield mark, "mp164-check", k*pixels[mark]+t, ""


def field_locations(filename):
    return [(r["id"], (float(r["lon_wgs84"]), float(r["lat_wgs84"])))
            for r in read_csv(AUDIT / filename)]


def comparison(mark, case, x, bound, origin, table, plate):
    p = geographic(origin, x)
    # Include *all* numbered stations irrespective of whether a depth exists.
    def nearest(rows):
        return sorted((distance(loc, p), key) for key, loc in rows if key[5] == mark)
    (d1, first), (d2, second) = nearest(table)[:2]
    dp, site = nearest(plate)[0]
    return dict(mark=mark, case=case, lon=f"{p[0]:.7f}", lat=f"{p[1]:.7f}",
                vent_m=round(abs(x)), bearing_deg=round(azimuth(x), 2), mark_test_m=bound,
                photo_arc_gap_m=round(arc_gap(x, mark)) if mark in PHOTOS else "",
                nearest=first, nearest_m=round(d1), next=second, next_m=round(d2),
                nearest_plate=site, nearest_plate_m=round(dp))


def wallace_checks(origin):
    """Compare the thesis GPS table, two possible datums and the archive station layer."""
    def dms(text):
        degrees, minutes, seconds = map(float, text.split())
        return degrees + minutes/60 + seconds/3600

    dem = modern_terrain()
    archived = read_csv(ARCHIVE / "mp164-wallace.csv")
    out = []
    for row in read_csv(ARCHIVE / "wallace-table-1.csv"):
        station = row["stationid"]
        source, = (a for a in archived if a["stationid"] == station)
        mp = float(source["long_nad83"]), float(source["lat_nad83"])
        gps = -dms(row["west_dms"]), dms(row["north_dms"])
        for case, point in (("MP164", mp), ("if-NAD83", gps), ("if-NAD27", modern(gps))):
            vec = project(origin, point)
            info = elevation(dem, point)
            out.append(dict(stationid=station, case=case, lon=f"{point[0]:.7f}", lat=f"{point[1]:.7f}",
                            mp164_gap_m=round(distance(mp, point), 1),
                            vent_m=round(abs(vec)), bearing_deg=round(azimuth(vec), 2),
                            minus_printed_m=round(abs(vec) - 1000*int(row["range_km"])),
                            dem_ft=info.get("dem_ft", ""), min_250m_ft=info.get("min_250m_ft", ""),
                            max_250m_ft=info.get("max_250m_ft", "")))
    return out


def build():
    origin = json.loads((AUDIT / "vent.json").read_text())["accepted_lonlat"]
    gnis = gazetteer()
    summit = project(origin, gnis["1414051"][1])
    crater = project(origin, gnis["1412855"][1])
    pixels = {r["mark"]: complex(float(r["x_px"]), -float(r["y_px"]))
              for r in read_csv(ARCHIVE / "gardner-pixels.csv")}
    k, t, diagnostic, residuals = endpoint_transforms(pixels, origin, summit)
    table = field_locations("station-positions.csv")
    plate = field_locations("plate-registration.csv")
    rows = [comparison(*args, origin, table, plate)
            for args in placement_cases(pixels, crater, summit, (k, t))]
    mp = read_csv(ARCHIVE / "mp164-samples.csv")
    # Compare the later CP5 layer with every event. These are three tests of
    # *one* year-labelled bed, without assigning it to an individual event.
    bed, = (r for r in mp if r["mentions_thickness"] == "yes")
    cp5 = project(origin, (float(bed["long_nad83"]), float(bed["lat_nad83"])))
    for mark in "JAS":
        rows.append(comparison(mark, "CP5-annual", cp5, "", origin, table, plate))
    checks = []
    for name, sites in (("adopted", table), ("plate", plate)):
        for key, point in sites:
            x = project(origin, point)
            if key[5] in PHOTOS and abs(x) < 12000:
                checks.append(dict(id=key, position=name, vent_m=round(abs(x)),
                                   bearing_deg=round(azimuth(x), 2),
                                   photo_arc_gap_m=round(arc_gap(x, key[5]))))
    return {"alignment.json": json_bytes(diagnostic), "endpoint-tests.csv": records(residuals),
            "placements.csv": records(rows), "photo-comparisons.csv": records(checks),
            "wallace-checks.csv": records(wallace_checks(origin))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, content in build().items():
        path = ARCHIVE / name
        if args.verify:
            if path.read_bytes() != content:
                raise SystemExit(f"Different diagnostic at {name}")
        else:
            path.write_bytes(content)


if __name__ == "__main__":
    main()
