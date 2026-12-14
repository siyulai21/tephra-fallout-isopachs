"""Compare Sacarosa markers with the two earlier grids and substrate samples."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment

from benchmarks import andes_misti_geometry as geo
from benchmarks import andes_misti_local as local


SRC, OUT = geo.SRC, local.OUT
MAPS = ("C2", "C4")
LIMITS = (75, 150, 300)
# EPSG:1208, the transformation specific to Peru. Use the same shifts in the
# deliberately out-of-zone check rather than allowing a different operation.
SHIFT = ("+proj=pipeline +step +inv +proj=utm +zone={zone} +south +ellps=intl "
         "+step +proj=push +v_3 +step +proj=cart +ellps=intl "
         "+step +proj=helmert +x=-279 +y=175 +z=-379 "
         "+step +inv +proj=cart +ellps=WGS84 +step +proj=pop +v_3 "
         "+step +proj=unitconvert +xy_in=rad +xy_out=deg")


def to_wgs84(zone, datum):
    if zone not in (18, 19):
        raise ValueError("Unexpected UTM zone")
    if datum == "WGS84":
        return Transformer.from_crs(32700+zone, 4326, always_xy=True)
    if datum == "PSAD56":
        return Transformer.from_pipeline(SHIFT.format(zone=zone))
    raise ValueError("Check horizontal datum")


def earlier(rows, name):
    readings = [r for r in rows if r["source"] == name]
    if len(readings) != 7:
        raise ValueError("Check all earlier ticks")
    values = []
    for axis in ("E", "N"):
        subset = [r for r in readings if r["axis"] == axis]
        pixels = np.array([float(r[q+"_px"]) for r in subset for q in ("near", "far")])
        metres = np.repeat([float(r["label_m"]) for r in subset], 2)
        a, b = np.linalg.lstsq(np.column_stack((pixels, np.ones_like(pixels))),
                               metres, rcond=None)[0]
        residual = a*pixels+b-metres
        values.append(dict(source=name, axis=axis, controls=len(metres),
                           origin_m=round(float(b), 5), metres_per_px=round(float(a), 8),
                           rms_m=round(float(np.mean(residual**2)**.5), 3),
                           max_m=round(float(max(abs(residual))), 3)))
    return values


def grid_xy(frame, x, y):
    return tuple(rec["origin_m"] + rec["metres_per_px"]*coord
                 for rec, coord in zip(frame, (x, y), strict=True))


def separate_grid(grid, name, zone=18, datum="WGS84"):
    data = local.marks(geo.read(SRC/"cuno-points.csv"), name)
    t = to_wgs84(zone, datum)
    return {k: t.transform(*grid_xy(grid, x, y)) for k, (x, y) in data.items()}


def marker_locations(case="east", shift=(0., 0.)):
    mapping = geo.frame("b", case)
    coords = {}
    for key, pt in local.marks(local.labels(), "b").items():
        lon, lat = mapping.lonlat(*pt)
        dx, dy = geo.metric(lat)
        coords[key] = float(lon+shift[0]/dx), float(lat+shift[1]/dy)
    return coords


def distances(first, second):
    a, b = np.array(tuple(first.values())), np.array(tuple(second.values()))
    x, y, u, v = np.broadcast_arrays(a[:, 0, None], a[:, 1, None],
                                     b[None, :, 0], b[None, :, 1])
    return np.asarray(geo.GEO.inv(x.copy(), y.copy(), u.copy(), v.copy())[2])


def assign(d, limit):
    """Maximise number of valid pairs, then minimise total separation.

    Rows can be unmatched at a fixed penalty above any feasible sum of
    valid distances. Each destination can be used at most once.
    """
    n, m = d.shape
    if not np.all(np.isfinite(d) & (d >= 0)) or not np.isfinite(limit) or limit <= 0:
        raise ValueError("Invalid distance or cutoff")
    penalty = (n+1)*limit
    cost = np.column_stack([np.where(d <= limit, d, 2*penalty), np.full((n, n), penalty)])
    original, chosen = linear_sum_assignment(cost)
    result = np.full(n, -1)
    result[original] = np.where(chosen < m, chosen, -1)
    return result


def matching(source, earlier_sites, sites, description, *, detail):
    d = distances(earlier_sites, sites)
    order = np.argsort(d, axis=1, kind="stable")
    names = list(sites)
    summaries, matches = [], []
    for limit in LIMITS:
        rec = dict(source=source, **description, limit_m=limit)
        use = assign(d, limit)
        array = d[np.arange(len(use)), order[:, 0]]
        nearest = int((array <= limit).sum())
        used = d[np.where(use >= 0)[0], use[use >= 0]]
        summaries.append(dict(**rec, n=len(use), n_nearest=nearest, n_unique=len(used),
                              nearest_median_m=round(float(np.median(array)), 2),
                              unique_max_m=round(float(max(used)), 2) if len(used) else "",
                              ambiguous=int(((d <= limit).sum(axis=1) > 1).sum())))
        if detail:
            for i, (site, pt) in enumerate(earlier_sites.items()):
                j1, j2 = order[i, :2]
                pick = use[i]
                az, _, distance = geo.GEO.inv(*geo.VENT, *pt)
                matches.append(dict(**rec, group=site, lon=round(pt[0], 8),
                                    lat=round(pt[1], 8), from_vent_km=round(distance/1000, 3),
                                    azimuth_deg=round(az % 360, 2),
                                    nearest=names[j1], closest_m=round(d[i, j1], 2),
                                    next_closest=names[j2], second_m=round(d[i, j2], 2),
                                    within=" ".join(names[j] for j in order[i] if d[i, j] <= limit),
                                    assigned=names[pick] if pick >= 0 else "",
                                    assigned_m=round(d[i, pick], 2) if pick >= 0 else ""))
    return summaries, matches


def dated(outcrops, case, sites):
    """Report distances to the printed centre and coordinate rounding box.

    Outside the box, nearest point by coordinate-wise clipping is used as a
    location check. It gives a small upper approximation to geodesic minimum
    distance. No actual measurement precision is inferred from the rounding.
    """
    for record in outcrops:
        obs = float(record["longitude"]), float(record["latitude"])
        centre = np.array(obs)
        x, y = geo.frame("b", case).xy(*obs)
        site_ids = list(sites)
        site_coords = np.array(list(sites.values()))
        sep = distances({1: obs}, sites)[0]
        for rank, ix in enumerate(np.argsort(sep, kind="stable"), 1):
            key, pt = site_ids[ix], site_coords[ix]
            clip = np.clip(pt, centre-.0005, centre+.0005)
            outside = float(geo.GEO.inv(*pt, *clip)[2])
            az, _, distance = geo.GEO.inv(*geo.VENT, *obs)
            yield dict(case=case, group=record["group"], sample=record["sample"],
                       x=round(float(x), 2), y=round(float(y), 2),
                       azimuth_deg=round(az % 360, 2), vent_km=round(distance/1000, 3),
                       id=key, rank=rank, from_sample_m=round(sep[ix], 2),
                       in_rounding_cell=int(np.all(pt == clip)),
                       from_clipped_point_m=round(outside, 2))


def tables():
    local.labels()
    ticks, summaries, matches = [], [], []
    grids = geo.read(SRC/"earlier-grid.csv")
    for key in MAPS:
        grid = earlier(grids, key)
        ticks.extend(grid)
        for case, zone, datum in product(geo.ORIGINS, (18, 19), ("WGS84", "PSAD56")):
            setup = dict(case=case, zone=zone, datum=datum)
            coords = separate_grid(grid, key, zone, datum)
            a, b = matching(key, coords, marker_locations(case), setup,
                            detail=zone == 18 and datum == "WGS84")
            summaries.extend(a)
            matches.extend(b)
    outcrops = geo.read(SRC/"dated.csv")
    pairs = [r for case in ("east", "literal")
             for r in dated(outcrops, case, marker_locations(case))]
    return {"older-ticks": ticks, "comparisons": summaries, "older-matches": matches,
            "dated-outcrops": pairs}


def raw_documents(directory):
    for r in geo.read(SRC/"documents.csv"):
        if geo.digest(directory/r["file"]) != r["sha256"]:
            raise ValueError("Check changed document "+r["file"])


def run(*, directory=None, write=False):
    if directory is not None:
        raw_documents(directory)
    for name, rows in tables().items():
        geo.write_or_check(OUT/f"{name}.csv", geo.tab(rows), write)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path)
    cli.add_argument("--write", action="store_true")
    run(**vars(cli.parse_args()))
