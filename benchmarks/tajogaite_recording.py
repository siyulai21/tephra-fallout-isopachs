"""Characterise the spatial precision, local relief and close pairs of Tajogaite sites.

The Shatto point file has no measurement-method attribute and an undocumented
Z axis. The change points below were selected after inspecting the file.
They describe recording regimes. They do not identify people or instruments.
"""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
from pyproj import Geod, Transformer

from benchmarks.tajogaite_sources import ROOT, REMOTE, check

AUDIT = ROOT / "data/audits/tajogaite-2021"
GEOD = Geod(ellps="WGS84")
INVERSE = Transformer.from_crs(32628, 4326, always_xy=True)
# First record, coordinate representation or upper bound on decimal places.
# Scalar labels 5 and 6 describe a clear grid at the source precision.
# "fine" describes other fractional positions without inferring precision.
BLOCKS = ((1, "5 decimals"), (212, "6 decimals"), (216, "fine"), (232, "8 decimals"),
          (245, "fine"), (262, "8 decimals"), (281, "fine"), (315, "6 decimals"),
          (317, "6 decimals"), (321, "6 decimals"), (323, "6 decimals"), (325, "6 decimals"),
          (331, "metre"), (347, "6 decimals"), (357, "5 decimals"),
          (397, "0.001 arcmin"), (416, "fine"))
WINDOWS = AUDIT / "shatto-relief.csv"


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def encode(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode()


def coordinates(site):
    return float(site["longitude"]), float(site["latitude"])


def compatible(site, point, tag):
    degrees = coordinates(site)
    if tag == "metre":
        values = [float(point[k]) for k in ("utm28n_east_m", "utm28n_north_m")]
        return all(abs(round(z)-z) < 1e-6 for z in values)
    if tag == "0.001 arcmin":
        return all(abs(round(60000*z)-60000*z) < .0001 for z in degrees)
    if tag.endswith("decimals"):
        return all(round(z, int(tag[0])) == z for z in degrees)
    if tag != "fine":
        raise ValueError("Unknown representation")
    return True


def relief(points, cache):
    from osgeo import gdal
    gdal.UseExceptions()
    dem = gdal.Open(str(check(cache / "cop30m.tif", REMOTE["cop30m.tif"][1])))
    gt = dem.GetGeoTransform()
    if gt[2] or gt[4] or dem.GetSpatialRef().GetAuthorityCode(None) != "4326":
        raise ValueError("Check elevation tile")
    rows = []
    for point in points:
        z = float(point["shp_z"])
        if not z:
            continue
        lon, lat = INVERSE.transform(float(point["utm28n_east_m"]), float(point["utm28n_north_m"]))
        i, j = map(int, gdal.ApplyGeoTransform(gdal.InvGeoTransform(gt), lon, lat))
        h = dem.ReadAsArray(i-12, j-12, 25, 25).astype(float)
        if f"{h[12, 12]:.1f}" != point["glo30_m"] or h.min() < 0:
            raise ValueError("Check elevation lookup")
        v, u = np.mgrid[-12:13, -12:13]
        x, y = gt[0] + gt[1] * (i + .5 + u), gt[3] + gt[5] * (j + .5 + v)
        d = GEOD.inv(np.full_like(x, lon), np.full_like(x, lat), x, y)[2]
        if min(d[0].min(), d[-1].min(), d[:, 0].min(), d[:, -1].min()) <= 250:
            raise ValueError("Increase elevation window")
        item = dict(id=point["id"], source_z=point["shp_z"], glo30_centre_m=point["glo30_m"])
        for radius in (50, 250):
            select = h[d <= radius]
            item.update({f"n_{radius}m": len(select), f"min_{radius}m": f"{select.min():.1f}",
                         f"max_{radius}m": f"{select.max():.1f}"})
        rows.append(item)
    return rows


def batches(points, sites, windows):
    expected = [s["id"] for s in points if float(s["shp_z"]) != 0]
    if list(windows) != expected:
        raise ValueError("Incomplete Z screen")
    rows = []
    for i, (start, tag) in enumerate(BLOCKS):
        last = BLOCKS[i+1][0]-1 if i+1 < len(BLOCKS) else len(points)
        block = points[start-1:last]
        errors = []
        outside = {50: 0, 250: 0}
        for p in block:
            k = p["id"]
            z = float(p["shp_z"])
            if not compatible(sites[k], p, tag):
                raise ValueError(f"Check coordinate precision at {k}")
            if not z:
                continue
            r = windows[k]
            if r["source_z"] != p["shp_z"] or r["glo30_centre_m"] != p["glo30_m"]:
                raise ValueError("Check terrain sample")
            errors.append(z - float(p["glo30_m"]))
            for radius in outside:
                outside[radius] += int(not float(r[f"min_{radius}m"]) <= z <= float(r[f"max_{radius}m"]))
        summary = np.percentile(errors, [0, 50, 100]) if errors else [None]*3
        def numeric(v):
            return "" if v is None else f"{v:.1f}"
        rows.append(dict(first=block[0]["id"], last=block[-1]["id"], coordinates=tag,
                         records=len(block), totals=sum(sites[p["id"]]["kind"] == "measurement" for p in block),
                         nonzero_z=len(errors), z_minus_glo_min=numeric(summary[0]),
                         z_minus_glo_median=numeric(summary[1]), z_minus_glo_max=numeric(summary[2]),
                         outside_50m=outside[50], outside_250m=outside[250]))
    return rows


def close_pairs(sites, placement):
    valid = [r for r in sites.values() if r["kind"] == "measurement" or r["reading"] == "inspected_no_bed"]
    xy = np.array([coordinates(r) for r in valid])
    i, j = np.triu_indices(len(valid), 1)
    # Cheap regional prefilter, well outside a 100 m geodesic at 28 deg N.
    select = np.max(abs(xy[i]-xy[j]), axis=1) < .002
    i, j = i[select], j[select]
    distance = GEOD.inv(*xy[i].T, *xy[j].T)[2]
    rows = []
    for n in np.argsort(distance):
        if distance[n] > 100:
            break
        a, b = valid[i[n]], valid[j[n]]
        x, y = [float(r["source_value_cm"]) for r in (a, b)]
        rows.append(dict(first=a["id"], second=b["id"], geodesic_m=f"{distance[n]:.2f}",
                         first_cm=a["source_value_cm"], second_cm=b["source_value_cm"],
                         abs_difference_cm=f"{abs(x-y):g}",
                         first_flow_margin_m=placement[a["id"]]["flow63_m"],
                         second_flow_margin_m=placement[b["id"]]["flow63_m"]))
    return rows


def build(cache=None):
    points = read(AUDIT / "shatto-points.csv")
    sites = {r["id"]: r for r in read(AUDIT / "localities.csv")}
    placement = {r["id"]: r for r in read(AUDIT / "placement.csv")}
    windows = relief(points, cache) if cache else read(WINDOWS)
    by_id = {r["id"]: r for r in windows}
    if len(by_id) != len(windows) or len(points) != 481:
        raise ValueError("Check source joins")
    summaries = batches(points, sites, by_id)
    return {WINDOWS: encode(windows), AUDIT / "shatto-recording.csv": encode(summaries),
            AUDIT / "close-pairs.csv": encode(close_pairs(sites, placement))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Recompute 50 m and 250 m local relief with GDAL")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, data in build(args.cache).items():
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"Recording screen changed at {path}")
        else:
            path.write_bytes(data)
        print(path.name, sha256(data).hexdigest())
