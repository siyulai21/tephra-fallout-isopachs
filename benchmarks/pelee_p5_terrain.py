"""Terrain plausibility at the reported Pelée P5 sample symbols. No field inferences."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np

from benchmarks.pelee_may_sources import encoded_csv
from benchmarks.pelee_p5_source import AUDIT
from benchmarks.pelee_p5_terrain_inputs import (
    FILL, FIXED, PROVENANCE, RADII, TO_IGN, WGS_TO_LL, Centre, Surface, Terrain, associated,
    centres, check_inputs, disk, level_distances, nearest_five, on_land, radar_nodes, rivers,
)

STATIONS = AUDIT / "terrain-centres.csv"
FEATURES = AUDIT / "terrain-features.csv"
MASKS = AUDIT / "terrain-masks.csv"
LEVELS = AUDIT / "terrain-levels.csv"
REPORT = AUDIT / "terrain-checks.json"
METHODS = ("ground", "surface", "paired-ground", "paired-surface")
HEIGHT_WIDTH = 10
RANGE_WIDTH = 50


def coordinates(xy):
    lon, lat = WGS_TO_LL.transform(*xy)
    return dict(e_32620=f"{xy[0]:.3f}", n_32620=f"{xy[1]:.3f}", lon=f"{lon:.8f}", lat=f"{lat:.8f}")


def station_rows(queries):
    points = np.column_stack(TO_IGN.transform(*np.array([q.xy for q in queries]).T))
    for q, (hi, lo) in zip(queries, level_distances(points), strict=True):
        yield dict(probe=q.key, site=q.site, unit=q.unit, plate=q.plate, interpretation=q.mode,
                   **coordinates(q.xy), reported_m=q.altitude, range_m=q.radius,
                   range_residual_m=f"{math.dist(q.xy, q.origin)-q.radius:.3f}",
                   to_anchor_m=f"{math.dist(q.xy, q.anchor):.3f}",
                   high_m=f"{hi:.2f}", low_m=f"{lo:.2f}")


def feature_rows(queries, parts):
    """Each distinct 50 m feature aperture is evaluated once, even when shared."""
    probes, rows = {}, []
    empty = dict(record="", part="", parts="", id="", name="", status="", source="", modified="",
                 length_m="", ties="")
    for q, key, pos, attrs, hi, lo, endpoint, mouth in associated(queries, parts):
        ident = ""
        if not endpoint or mouth:
            ident = probes.setdefault(pos, f"C{len(probes)+1:03}")
        item = {**empty, **attrs}
        rows.append(dict(centre=q.key, feature=key, probe=ident, **coordinates(pos),
                         offset_m=f"{math.dist(q.xy, pos):.2f}", high_m=f"{hi:.2f}",
                         low_m=f"{lo:.2f}", mouth=int(mouth) if endpoint else "", **item))
    return rows, {k: xy for xy, k in probes.items()}


def frequencies(codes):
    return "|".join(f"{int(c)}={n}" for c, n in sorted(Counter(codes.tolist()).items()))


def quantiles(values):
    if not len(values):
        return [""]*5
    return [f"{v:.3f}" for v in np.quantile(values, [0, .1, .5, .9, 1])]


def one_method(probe, radius, method, mask, x, y, z, centre, target: Centre | None):
    """Store actual node offsets, leaving target comparisons empty for ancillary features."""
    i, = np.nonzero(mask)
    dist = np.hypot(x[i]-centre[0], y[i]-centre[1])
    if len(i) and max(dist) > radius:
        raise ValueError("Node outside the requested disk")
    nearest = i[np.argmin(dist)] if len(i) else None
    lo, q10, q50, q90, hi = quantiles(z[i])
    row = dict(probe=probe, radius_m=radius, method=method, n=len(i),
               nearest_e="" if nearest is None else f"{x[nearest]:.3f}",
               nearest_n="" if nearest is None else f"{y[nearest]:.3f}",
               nearest_distance_m="" if nearest is None else f"{min(dist):.3f}",
               nearest_m="" if nearest is None else f"{z[nearest]:.3f}",
               min_m=lo, q10_m=q10, median_m=q50, q90_m=q90, max_m=hi)
    if target is None:
        return dict(row, n_height="", first_height_m="", n_range="", n_joint="", first_joint_m="")
    altitude = np.abs(z[i].astype(float)-target.altitude) <= HEIGHT_WIDTH
    ref = np.hypot(x[i]-target.origin[0], y[i]-target.origin[1])
    radial = np.abs(ref-target.radius) <= RANGE_WIDTH
    joint = altitude & radial
    return dict(row, n_height=sum_int(altitude), first_height_m=first(dist, altitude),
                n_range=sum_int(radial), n_joint=sum_int(joint), first_joint_m=first(dist, joint))


def first(dist, ok):
    return f"{np.min(dist[ok]):.3f}" if np.any(ok) else ""


def sum_int(mask):
    return int(np.count_nonzero(mask))


def flags(inside, high, low, valid, suffix):
    d = dict(n=sum_int(inside), high=sum_int(inside & high), low=sum_int(inside & low),
             high_only=sum_int(inside & high & ~low), low_only=sum_int(inside & low & ~high),
             invalid=sum_int(inside & ~valid), invalid_high=sum_int(inside & high & ~valid))
    return {k+suffix: v for k, v in d.items()}


def strict_radar(fields):
    return (np.isfinite(fields["DEM"]) & (fields["EDM"] == 1)
            & (fields["FLM"] == 2) & (fields["WBM"] == 0))


def sample(probe, xy, target, terrain, surface):
    """One disk or three nested disks. All pair tests use both actual node locations."""
    radii = RADII if target else (50,)
    g_x, g_y = disk(xy, max(radii))
    ground, source = terrain.sample(g_x, g_y)
    g_hi, g_lo = on_land(g_x, g_y)
    g_valid = ground != FILL
    g_d = np.hypot(g_x-xy[0], g_y-xy[1])

    s_x, s_y, rows, cols = radar_nodes(xy, max(radii))
    fields = surface.sample(rows, cols)
    dsm = fields["DEM"].astype(float)
    s_hi, s_lo = on_land(s_x, s_y)
    s_valid = strict_radar(fields)
    s_d = np.hypot(s_x-xy[0], s_y-xy[1])

    p_x, p_y = nearest_five(s_x), nearest_five(s_y)
    paired, paired_source = terrain.sample(p_x, p_y)
    p_hi, _ = on_land(p_x, p_y)
    p_d = np.hypot(p_x-xy[0], p_y-xy[1])
    offset = np.hypot(p_x-s_x, p_y-s_y)
    if np.any(offset > 5 / np.sqrt(2)) or len(set(zip(p_x, p_y, strict=True))) != len(p_x):
        raise ValueError("Unexpected match to native nodes")

    for radius in radii:
        g_in, s_in = g_d <= radius, s_d <= radius
        g_keep = g_in & g_hi & g_valid
        s_keep = s_in & s_hi & s_valid
        in_disk = s_keep & (p_d <= radius)
        in_land = in_disk & p_hi
        pair = in_land & (paired != FILL)
        delta = dsm[pair]-paired[pair]
        d_min, d10, d50, d90, d_max = quantiles(delta)
        hem = fields["HEM"][s_keep]
        hem_ok = np.isfinite(hem) & (hem >= 0)
        h_min, h10, h50, h90, h_max = quantiles(hem[hem_ok])
        cover = dict(
            probe=probe, radius_m=radius,
            **flags(g_in, g_hi, g_lo, g_valid, "_5"), kept_5=sum_int(g_keep),
            source_5=frequencies(source[g_keep]),
            **flags(s_in, s_hi, s_lo, s_valid, "_30"), kept_30=sum_int(s_keep),
            edm=frequencies(fields["EDM"][s_in]), flm=frequencies(fields["FLM"][s_in]),
            wbm=frequencies(fields["WBM"][s_in]), hem_missing=sum_int(~hem_ok),
            hem_min=h_min, hem_q10=h10, hem_median=h50, hem_q90=h90, hem_max=h_max,
            pair_in_disk=sum_int(in_disk), pair_in_land=sum_int(in_land), pairs=sum_int(pair),
            pair_sources=frequencies(paired_source[pair]),
            max_pair_offset_m=f"{max(offset[pair]):.4f}" if np.any(pair) else "",
            diff_min=d_min, diff_q10=d10, diff_median=d50, diff_q90=d90, diff_max=d_max,
        )
        details = [
            one_method(probe, radius, method, mask, x, y, z, xy, target)
            for method, (mask, x, y, z) in zip(METHODS, (
                (g_keep, g_x, g_y, ground), (s_keep, s_x, s_y, dsm),
                (pair, p_x, p_y, paired), (pair, s_x, s_y, dsm)), strict=True)
        ]
        yield cover, details


def extract(work):
    queries = centres()
    files = check_inputs(work)
    terrain, surface = Terrain(files), Surface(files)
    markers = list(station_rows(queries))
    features, controls = feature_rows(queries, list(rivers(files)))
    masks, details = [], []
    tasks = [(q.key, q.xy, q) for q in queries]+[(k, xy, None) for k, xy in controls.items()]
    for probe, xy, target in tasks:
        for counts, rows in sample(probe, xy, target, terrain, surface):
            masks.append(counts)
            details.extend(rows)
    if set(terrain.data) != {k for k in files if k.endswith(".asc")}:
        raise ValueError("Unused or omitted DTM tiles")
    return {STATIONS: markers, FEATURES: features, MASKS: masks, LEVELS: details}


def _count(value):
    return sum(int(pair.split("=")[1]) for pair in value.split("|") if pair)


def reconcile(tables):
    """Check the support denominators and branch nesting without upstream material."""
    queries = centres()
    markers, features, masks, levels = (tables[k] for k in (STATIONS, FEATURES, MASKS, LEVELS))
    if encoded_csv(markers) != encoded_csv(list(station_rows(queries))):
        raise ValueError("Station geometry changed")
    by_probe = {q.key: q for q in queries}
    aux = {}
    labels = ["high", "low"]+[kind+end for kind in ("river", "named") for end in ("", "-first", "-last")]
    if [(r["centre"], r["feature"]) for r in features] != [(q.key, k) for q in queries for k in labels]:
        raise ValueError("Incomplete paired channel or shoreline inventory")
    for row in features:
        endpoint = "-" in row["feature"]
        if endpoint:
            if bool(row["probe"]) != bool(int(row["mouth"])):
                raise ValueError("Endpoint probe has inconsistent mouth status")
            if abs(abs(float(row["high_m"]))-50) > .005 and bool(row["probe"]) != (abs(float(row["high_m"])) < 50):
                raise ValueError("Mouth too far from the high line or omitted")
        elif not row["probe"]:
            raise ValueError("Missing feature probe")
        xy = float(row["e_32620"]), float(row["n_32620"])
        if abs(math.dist(xy, by_probe[row["centre"]].xy)-float(row["offset_m"])) > .006:
            raise ValueError("Inconsistent feature offset")
        if row["probe"] and aux.setdefault(row["probe"], xy) != xy:
            raise ValueError("Inconsistent shared feature position")
    probes = [(q.key, r) for q in queries for r in RADII]+[(k, 50) for k in aux]
    if [(r["probe"], int(r["radius_m"])) for r in masks] != probes or [
            (r["probe"], int(r["radius_m"]), r["method"]) for r in levels
    ] != [(k, r, m) for k, r in probes for m in METHODS]:
        raise ValueError("Missing, duplicated or reordered probes")
    for k, m in enumerate(masks):
        for res in ("_5", "_30"):
            if (int(m["high"+res])-int(m["invalid_high"+res]) != int(m["kept"+res]) or
                    int(m["high"+res])-int(m["high_only"+res]) != int(m["low"+res])-int(m["low_only"+res])):
                raise ValueError("Unreconciled masked support")
        if (_count(m["source_5"]) != int(m["kept_5"]) or _count(m["pair_sources"]) != int(m["pairs"]) or
                any(_count(m[a]) != int(m["n_30"]) for a in ("edm", "flm", "wbm"))):
            raise ValueError("Unreconciled provenance or edit flags")
        if not (0 <= int(m["pairs"]) <= int(m["pair_in_land"]) <= int(m["pair_in_disk"]) <= int(m["kept_30"])):
            raise ValueError("Inconsistent pair filtering")
        for j, fld in enumerate(("kept_5", "kept_30", "pairs", "pairs")):
            row = levels[4*k+j]
            n = int(row["n"])
            if n != int(m[fld]):
                raise ValueError("Inconsistent elevation and support count")
            if n:
                v = [float(row[a]) for a in ("min_m", "q10_m", "median_m", "q90_m", "max_m")]
                if not (v == sorted(v) and v[0] <= float(row["nearest_m"]) <= v[-1]):
                    raise ValueError("Inconsistent height order")
            if row["probe"] in by_probe:
                a, r, jnt = (int(row[a]) for a in ("n_height", "n_range", "n_joint"))
                if not (0 <= jnt <= min(a, r) <= max(a, r) <= n and jnt >= a+r-n):
                    raise ValueError("Joint compatibility counts inconsistent")
            elif row["n_height"] or row["n_range"] or row["n_joint"]:
                raise ValueError("Control feature assigned a sample target")
    return by_probe, aux


def report(raw):
    tables = {p: list(csv.DictReader(io.StringIO(b.decode("utf-8")))) for p, b in raw.items()}
    by_probe, aux = reconcile(tables)
    outcome = []
    for method in METHODS:
        for radius in RADII:
            for mode in ("map", "ray"):
                for plate in ("F2", "S1"):
                    q = {k: c for k, c in by_probe.items() if c.plate == plate and c.mode == mode}
                    data = [d for d in tables[LEVELS] if d["method"] == method and d["probe"] in q
                            and int(d["radius_m"]) == radius and int(d["n"])]
                    diffs = np.array([float(d["nearest_m"])-q[d["probe"]].altitude for d in data])
                    outcome.append(dict(
                        method=method, radius_m=radius, mode=mode, plate=plate, available=len(data),
                        nearest_height=sum_int(abs(diffs) <= HEIGHT_WIDTH),
                        any_height=sum(int(d["n_height"]) > 0 for d in data),
                        any_range=sum(int(d["n_range"]) > 0 for d in data),
                        any_joint=sum(int(d["n_joint"]) > 0 for d in data),
                        median_abs_nearest_m=round(float(np.median(abs(diffs))), 3) if len(data) else None,
                    ))
    return dict(
        input_hashes={p.name: h for p, h in FIXED.items()},
        derivatives={p.name: sha256(b).hexdigest() for p, b in raw.items()},
        probes=len(by_probe), distinct_feature_probes=len(aux), mnt_provenance=PROVENANCE,
        height_tolerance_m=HEIGHT_WIDTH, radius_tolerance_m=RANGE_WIDTH,
        sites=12, outcomes=outcome,
    )


def run(work=None, *, verify=True):
    paths = (STATIONS, FEATURES, MASKS, LEVELS)
    if work:
        data = extract(work)
        raw = {p: encoded_csv(a) for p, a in data.items()}
    else:
        if not verify:
            raise ValueError("Rebuilding the tables requires the original public source files")
        raw = {p: p.read_bytes() for p in paths}
    result = report(raw)
    if verify:
        for path, contents in raw.items():
            if contents != path.read_bytes():
                raise ValueError(f"Source replay differs at {path.name}")
    else:
        for path, contents in raw.items():
            path.write_bytes(contents)
    encoded = (json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2)+"\n").encode()
    if verify:
        if encoded != REPORT.read_bytes():
            raise ValueError("Stored surface and terrain diagnostics differ")
    else:
        REPORT.write_bytes(encoded)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="Local folder of original downloads and extracted members")
    parser.add_argument("--verify", action="store_true", help="Compare with the archived tables and diagnostics")
    args = parser.parse_args()
    result = run(args.upstream, verify=args.verify)
    print(result["probes"], "station hypotheses and", result["distinct_feature_probes"], "unique feature controls")


if __name__ == "__main__":
    main()
