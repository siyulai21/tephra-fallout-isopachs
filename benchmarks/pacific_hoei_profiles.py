"""Partition validated Hōei A maps near the source and compute diagnostic losses."""
import argparse
from itertools import islice
import json
from pathlib import Path
from time import process_time, perf_counter

import numpy as np

from benchmarks.pacific_hoei_ground import Surface, membership, shapes
from benchmarks.pacific_hoei_origin import (
    ENGINE, NEW, OUT, PANELS, REGISTERED, SCRATCH, WORK, atomic_json, digest, elapsed, layout, obtain, require,
)
from benchmarks.pacific_hoei_variants import GEOD
from src.Laea import make_laea_transform
from src.empirical_isopach.core.earth import EarthDomain, earth_cells

LEVELS = ("q25", "median", "q75")
EDGES = (0., .05, .1, .25, .5, .75, 1., 1.5, 2., 2.5, 3., 4.)
RULES = {"coarse": (4, 36, .5), "fine": (8, 72, .25), "refine": (12, 144, .75)}
CAPS = (.4, 1., 5., 10., 25.)
MASKS = ("craters", "buffer", "slope30", "slope40", "craters_or_slope30")
VERSION = "hoei-profiles-1"


def domain_summary(data, post, meta, source):
    domain = EarthDomain.wgs84(meta["vent_lonlat"][1])
    r, d = domain.rho(data.xy), np.linalg.norm(data.xy, axis=1)
    i, j = int(r.argmin()), int(d.argmin())
    require(0 < r[i] < 5. and np.isclose(post.regional.continuation.inner_radius_km, r[i],
                                         rtol=1.e-10, atol=1.e-12), "Inner radius differs from training")
    require(len(data.xy) == len(source) and
            np.array_equal(np.sort(data.row_ids), np.arange(2, 2+len(source))), "Station order")
    canonical = [source[int(row)-2] for row in data.row_ids]
    cm = np.array([float(row["Thickness"]) for row in canonical])
    require(np.allclose(cm, np.exp(data.log_value), rtol=1.e-12), "Station identity")
    return dict(nearest=canonical[i]["EvidenceID"], inner_km=float(r[i]),
                nearest_euclidean=canonical[j]["EvidenceID"], euclidean_km=float(d[j]),
                sampled_cm=float(cm[i]), axis_scale=domain.axis_scale)


def grid(vent, nearest, rule):
    """Each edge coincides with a quadrature boundary, including the radius fixed by the training data."""
    domain = EarthDomain.wgs84(vent[1])
    low = np.unique([*EDGES, nearest])
    order, angular, phase = RULES[rule]
    cells = earth_cells(domain, [*low, domain.rho_max], order, angular, 8., phase)
    xy, weights = zip(*islice(cells, len(low)-1), strict=True)
    xy = np.concatenate(xy)
    weights = np.concatenate(weights)
    edges = list(zip(low[:-1], low[1:], strict=True))
    bins = np.repeat(np.arange(len(edges)), order*angular)
    radius = domain.rho(xy)
    require((weights > 0).all() and ((radius > low[bins]) & (radius < low[bins+1])).all(), "Quadrature grid")
    require(abs(np.bincount(bins, weights)-np.pi*np.diff(low**2)).max() < 1.e-8, "Annular area")
    return xy, weights, radius, edges, bins


def field(post, xy):
    out = np.exp(post.quantiles(xy))
    require(out.shape == (3, len(xy)) and np.isfinite(out).all() and
            (out > 0).all() and (np.diff(out, axis=0) >= 0).all(), "Thickness probes")
    return out


def fixed_sites(post, vent, sites, polygons, terrain):
    """Origin once at exact model (0,0), fixed field sites evaluated irrespective of origin."""
    project = make_laea_transform(*vent)[0]
    ld = {"vent": vent} | sites
    lon, lat = np.array(list(ld.values())).T
    xy = np.column_stack(project.transform(lon, lat))
    require(np.linalg.norm(xy[0]) < 1.e-7, "Projection centre")
    xy[0] = 0.
    distance = GEOD.inv(np.full_like(lon, vent[0]), np.full_like(lat, vent[1]), lon, lat)[2]
    clipped, buffered = membership(polygons, xy)
    domain = EarthDomain.wgs84(vent[1])
    radii = domain.rho(xy)
    depth = field(post, xy)
    height, slope = terrain.query(13, lon, lat)
    h2, s2 = terrain.query(14, lon, lat)
    return [dict(site=key, lon=lon[i], lat=lat[i], distance_m=distance[i], rho_km=radii[i],
                 in_crater=bool(clipped[i]), in_buffer=bool(buffered[i]),
                 elev13_m=height[i], slope13_deg=slope[i], elev14_m=h2[i], slope14_deg=s2[i],
                 **{k+"_cm": depth[j, i] for j, k in enumerate(LEVELS)}) for i, key in enumerate(ld)]


def rings(ranges, bins, depth, area, elevation, slope):
    for i, (lo, hi) in enumerate(ranges):
        selected = bins == i
        w = area[selected]
        a = w.sum()
        z = elevation[selected]
        s = slope[selected]
        info = dict(from_km=lo, to_km=hi, area_km2=a, nodes=len(w),
                    min_elev_m=z.min(), max_elev_m=z.max(), mean_elev_m=z @ w/a,
                    mean_slope_deg=s @ w/a, above_30_deg_km2=w[s >= 30].sum(),
                    above_40_deg_km2=w[s >= 40].sum())
        for label, values in zip(LEVELS, depth[:, selected], strict=True):
            over = {f"over_{int(round(c*100))}cm_km2": w[values > c*100].sum() for c in CAPS}
            yield dict(level=label, **info, min_cm=values.min(), max_cm=values.max(),
                       mean_cm=values @ w/a, integral_km3=(values @ w)*1.e-5, **over)


def changes(depth, area, inner, masks, whole):
    """Prescribed piecewise cap or exclusion. No posterior conditioning."""
    for label, value, total in zip(LEVELS, depth, whole, strict=True):
        part = value @ area*1.e-5
        exterior = total-part
        require(exterior >= 0., "Negative exterior inferred")
        for action in ("unaltered", "drop_inner", *(f"cap_{round(100*c)}cm" for c in CAPS), *MASKS):
            original = value
            if action == "unaltered":
                changed = value
            elif action == "drop_inner":
                changed = np.where(inner, 0., value)
            elif action.startswith("cap_"):
                limit = float(action[4:-2])
                changed = np.where(inner, np.minimum(value, limit), value)
            else:
                changed = np.where(masks[action], 0., value)
            affected = original > changed
            lost = (original-changed) @ area*1.e-5
            kept = (changed @ area)*1.e-5+exterior
            require(lost >= 0. and kept >= 0. and np.isclose(lost+kept, total, atol=1.e-9, rtol=1.e-9),
                    "Diagnostic mass balance")
            yield dict(level=label, treatment=action, affected_km2=area[affected].sum(),
                       loss_km3=lost, loss_share=lost/total, remaining_km3=kept)


def query_grid(terrain, vent, xy):
    inv = make_laea_transform(*vent)[1]
    return terrain.query(13, *inv.transform(*xy.T))


def sample(post, vent, polygons, terrain, nearest, whole, rule):
    xy, a, r, limits, bins = grid(vent, nearest, rule)
    z, s = query_grid(terrain, vent, xy)
    crater, buffer = membership(polygons, xy)
    keep = r < 4.
    mask = {"craters": crater & keep, "buffer": buffer & keep, "slope30": (s >= 30.) & keep,
            "slope40": (s >= 40.) & keep, "craters_or_slope30": (crater | (s >= 30.)) & keep}
    require((~crater | buffer).all(), "Invalid mask inclusion")
    depth = field(post, xy)
    rows = list(rings(limits, bins, depth, a, z, s))
    effects = list(changes(depth, a, r < nearest, mask, whole))
    cumulative = {}
    for label, edge in zip(("km1", "km2", "km3", "km4", "inner"), (1., 2., 3., 4., nearest), strict=True):
        values = depth @ (a*(r < edge))*1.e-5
        check = np.array([sum(x["integral_km3"] for x in rows if x["level"] == k and x["to_km"] <= edge)
                          for k in LEVELS])
        require(np.allclose(values, check, rtol=1.e-9, atol=1.e-9) and (values < whole).all(),
                "Annulus summation")
        cumulative[label] = values.tolist()
    return dict(rings=rows, changes=effects, cumulative=cumulative)


def refinement(early, late, earth_three):
    def relative(a, b):
        return float(abs(np.asarray(a)/np.asarray(b)-1.).max())
    a, b = early["cumulative"], late["cumulative"]
    ri = relative(a["inner"], b["inner"])
    r3 = relative(a["km3"], b["km3"])
    check = relative(b["km3"], earth_three)
    pairing = list(zip(early["changes"], late["changes"], strict=True))
    require(all((r["level"], r["treatment"]) == (s["level"], s["treatment"]) for r, s in pairing),
            "Changed diagnostic definition")
    shift, key = max((abs(s["loss_share"]-r["loss_share"]), s["level"]+"/"+s["treatment"])
                     for r, s in pairing)
    return dict(inner_relative=ri, three_relative=r3, three_earth_relative=check, share_shift=shift,
                largest_shift=key, passed=bool(max(ri, r3, check) < .01 and shift <= .02))


def input_path(name, base, scratch):
    return (scratch/"fields"/name/"input.csv" if name in NEW else base/"inputs"/(name+".csv"))


def signature(name, base, scratch, terrain):
    from benchmarks.pacific_hoei_origin import core_bytes
    from hashlib import sha256
    designs = layout()[0]
    checked = (sha256(core_bytes(base, name)).hexdigest() if name in NEW else designs[name]["fitting_sha256"])
    require(digest(input_path(name, base, scratch)) == checked, "Changed fitting data")
    return dict(version=VERSION, design=REGISTERED, engine=ENGINE, case=name,
                fitting_sha256=checked, tile_sha256=terrain.sources)


def evaluate(name, base, scratch, terrain):
    from benchmarks.european_airfall import read_csv
    data, meta, post, summary, first = obtain(name, base, scratch)
    source = read_csv(input_path(name, base, scratch))
    radial = domain_summary(data, post, meta, source)
    vent = meta["vent_lonlat"]
    polygons, geo = shapes(tuple(vent))
    points = fixed_sites(post, vent, layout()[-1], polygons, terrain)
    total = np.array([summary[k+"_map_km3"] for k in LEVELS])
    runs, diagnostics = {}, {}
    previous = None
    for rule in RULES:
        layers = sample(post, vent, polygons, terrain, radial["inner_km"], total, rule)
        runs[rule] = layers
        if previous is not None:
            diagnostics[rule] = refinement(previous, layers, first)
            if diagnostics[rule]["passed"]:
                break
        previous = layers
    final = next(reversed(diagnostics))
    ok = summary["regional_numerics_passed"] and summary["integration_passed"] and diagnostics[final]["passed"]
    return dict(summary=summary | radial, geometry=geo, anchors=points, rules=runs,
                resolution=diagnostics, final=final, passed=bool(ok))


def resume(name, base, scratch, terrain):
    t0 = process_time(), perf_counter()
    out = scratch/"profiles"/(name+".json")
    key = signature(name, base, scratch, terrain)
    if out.is_file():
        doc = json.loads(out.read_bytes())
        require(doc["identity"] == key, "Stale panel checkpoint")
        print(name, "already present", doc["result"]["passed"], flush=True)
        return
    print(name, "start", key["fitting_sha256"], flush=True)
    result = evaluate(name, base, scratch, terrain)
    atomic_json(out, dict(identity=key, result=result, **elapsed(t0)))
    print(name, "done", result["passed"], result["final"], elapsed(t0), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", nargs="*", help="One or more panel IDs. Default all.")
    parser.add_argument("--base", type=Path, default=WORK)
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--tiles", type=Path, help="Directory of original GSI DEM TXT tiles.")
    args = parser.parse_args()
    names = args.panels or PANELS
    require(set(names) <= set(PANELS) and len(names) == len(set(names)), "Unexpected panel")
    terrain = Surface(args.tiles)
    for name in names:
        resume(name, args.base, args.scratch, terrain)


if __name__ == "__main__":
    main()
