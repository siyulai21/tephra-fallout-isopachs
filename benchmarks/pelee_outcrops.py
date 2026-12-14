"""Test outcrop identity around Pelée B01–B03. No 1902 assignments are inferred."""
from __future__ import annotations

import argparse
from hashlib import sha256
import itertools
import json
from math import dist, hypot

from pyproj import Geod, Transformer
from pyproj.transformer import TransformerGroup

from benchmarks import martinique_ign as ign
from benchmarks.pelee_may_sources import AUDIT, encoded_csv, read
from benchmarks.pelee_outcrop_source import (
    BLUE, CONTROLS, EDITION, GLYPHS, INDEX, NAMES, POSITIONS, RADIUS, SECOND, THRESHOLDS,
    TRIANGLES, Grid, centroid, targets, tick,
)

CENTRES = AUDIT / "outcrop-centres.csv"
RANKS = AUDIT / "outcrop-candidates.csv"
CHECKS = AUDIT / "outcrop-checks.json"
TOLL = Transformer.from_crs(32620, 4326, always_xy=True)
WGS = Geod(ellps="WGS84")
B_RADIUS = 348
INK = {"S4": 24, "MD23": 22, "P5": 14}
NEW = {"E12", "E13", "E14", "W07"}


def grids():
    source = read(CONTROLS)
    return {e: Grid.from_controls([r for r in source if r["edition"] == e]) for e in EDITION}


def midpoint(r):
    return tuple((int(r[k+"min"])+int(r[k+"max"]))/2 for k in ("x", "y"))


def collection(registration, anchors, threshold):
    sites = {e: {} for e in EDITION}
    for r in read(GLYPHS):
        if int(r["min_rgb"]) != threshold or int(r["dark_of_72"]) < 56:
            continue
        edition = r["edition"]
        uv = centroid(r)
        en = registration[edition].project(*uv)
        x, y = (edition.lower()+"_"+s for s in ("x", "y"))
        distance, key = min((dist(uv, (int(m[x]), int(m[y]))), k)
                            for k, m in anchors.items() if m[x])
        if distance > 2 or key in sites[edition]:
            raise ValueError(f"Unmatched or repeated map glyph in {edition} at {uv}")
        sites[edition][key] = (r, en)
    for e, group in sites.items():
        if group.keys() != anchors.keys() - (set() if e == "P5" else NEW):
            raise ValueError(f"Check coverage of {e} at RGB {threshold}")
    return sites


def geographic_rows(g, names, sites, variants):
    second = {(r["edition"], r["key"]): r for r in read(SECOND)}
    result = []
    for edition, group in sites.items():
        for key, (r, en) in sorted(group.items()):
            rn = names[key]
            lon, lat = TOLL.transform(*en)
            x, y = ign.REF.transform(lon, lat)
            u, v = centroid(r)
            review = second.pop((edition, key), None)
            error = None
            if review is not None:
                left, top, _, _ = getattr(EDITION[edition], review["crop"])
                error = hypot(u-left-int(review["u"]), v-top-int(review["v"]))
                if error > 1.5:
                    raise ValueError("Independent reader displacement above 1.5 px")
            span = max(dist(en, variant[edition][key][1]) for variant in variants)
            result.append(dict(
                edition=edition, key=key, reading=rn["reading"],
                local_label=rn[edition.lower()+"_label"], x_px=f"{u:.4f}", y_px=f"{v:.4f}",
                e_32620=f"{en[0]:.3f}", n_32620=f"{en[1]:.3f}",
                lon=f"{lon:.8f}", lat=f"{lat:.8f}", high_m=f"{ign.shore_distance(x, y):.2f}",
                low_m=f"{ign.shore_distance(x, y, ign.LOW):.2f}",
                bbox_m=f"{dist(en, g[edition].project(*midpoint(r))):.3f}",
                threshold_m=f"{span:.3f}", second_px="" if error is None else f"{error:.4f}",
            ))
    if second:
        raise ValueError("Unreconciled second reading")
    return result


def by_proximity(group, en):
    return sorted((dist(en, site), k, site) for k, (_, site) in group.items()
                  if dist(en, site) <= RADIUS)


def rankings(g, names, sites):
    for e, group in sites.items():
        ink = INK[e] * g[e].ex
        for name, en in targets().items():
            for rank, (metric, key, point) in enumerate(by_proximity(group, en), 1):
                geodesic = WGS.inv(*TOLL.transform(*en), *TOLL.transform(*point))[2]
                yield dict(edition=e, mark=name, rank=rank, key=key, reading=names[key]["reading"],
                           east_m=f"{point[0]-en[0]:.2f}", north_m=f"{point[1]-en[1]:.2f}",
                           grid_m=f"{metric:.2f}", geodesic_m=f"{geodesic:.2f}",
                           in_B=int(metric <= B_RADIUS), overlap=int(metric <= B_RADIUS+ink))


def joint(group):
    """If each B were assigned to a distinct register glyph within its search radius."""
    distances = [by_proximity(group, en) for en in targets().values()]
    options = []
    for triad in itertools.product(*distances):
        ds, keys, _ = zip(*triad)
        if len(set(keys)) == 3:
            options.append((sum(ds), max(ds), keys, ds))
    out = {}
    for metric, solutions in (("sum", options), ("maximum", [(m, s, k, d) for s, m, k, d in options])):
        _, _, keys, ds = min(solutions)
        out[metric] = dict(keys=list(keys), grid_m=[round(d, 2) for d in ds],
                           max_m=round(max(ds), 2), sum_m=round(sum(ds), 2))
    return out


def calibration(g, sites):
    result = {}
    v = next(r for r in read(POSITIONS) if r["mark"] == "V01")
    s3 = (float(v["e_32620"]), float(v["n_32620"]))
    for r in read(TRIANGLES):
        e = r["edition"]
        grid = g[e]
        scale = (int(r["black2_x0"])+int(r["black2_x1"])-int(r["black1_x0"])-int(r["black1_x1"]))/4
        en = grid.project(*centroid(r))
        mid = grid.project(*midpoint(r))
        result[e] = dict(
            tick_centres=[round(tick(row), 6) for row in read(CONTROLS) if row["edition"] == e],
            metres_per_pixel=[round(x, 8) for x in (grid.ex, grid.ny)],
            one_km_bar_m=round(scale*grid.ex, 3),
            summit_centroid_m=[round(x, 2) for x in en],
            summit_bbox_m=[round(x, 2) for x in mid],
            centroid_to_S3_m=round(dist(en, s3), 2),
            count=len(sites[e]), ink_radius_m=round(INK[e]*grid.ex, 2),
            distinct_minima=joint(sites[e]),
        )
    return result


def alternative_datums(sites):
    # Force the named Helmert alternative, to avoid automatic datum pipeline choice.
    candidates = TransformerGroup(2973, 32620, always_xy=True).transformers
    martinique = next(t for t in candidates if "Martinique 1938 to WGS 84 (2)" in t.description)
    rgaf = Transformer.from_crs(5490, 32620, always_xy=True)
    out = {}
    for e in ("MD23", "P5"):
        checks = {}
        for datum, transformer in (("32620", None), ("5490", rgaf), ("2973", martinique)):
            offsets = []
            for key, (_, anchor) in sites["S4"].items():
                en = sites[e][key][1]
                if transformer:
                    en = transformer.transform(*en)
                offsets.append(dist(en, anchor))
            checks[datum] = dict(n=len(offsets), min_m=round(min(offsets), 3),
                                 max_m=round(max(offsets), 3))
        out[e] = checks
    return out


def calculate():
    g = grids()
    names = {r["key"]: r for r in read(INDEX)}
    categories = {t: collection(g, names, t) for t in THRESHOLDS}
    s = categories[228]
    locations = geographic_rows(g, names, s, categories.values())
    ranked = list(rankings(g, names, s))
    mc = g["MD23"].project(*centroid(read(BLUE)[0]))
    summaries = dict(
        plates=calibration(g, s),
        shared_to_S4_by_assumed_epsg=alternative_datums(s),
        mc_32620=[round(x, 2) for x in mc],
        mc_to_B01_m=round(dist(mc, targets()["B01"]), 2),
        max_abs_grid_vs_geodesic_m=round(max(abs(float(r["grid_m"])-float(r["geodesic_m"]))
                                            for r in ranked), 2),
        max_threshold_m=max(float(r["threshold_m"]) for r in locations),
        max_bbox_m=max(float(r["bbox_m"]) for r in locations),
        max_independent_px=max(float(r["second_px"]) for r in locations if r["second_px"]),
        files_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in
                      (POSITIONS, CONTROLS, GLYPHS, TRIANGLES, INDEX, SECOND, BLUE, NAMES)},
    )
    return {CENTRES: encoded_csv(locations), RANKS: encoded_csv(ranked),
            CHECKS: (json.dumps(summaries, indent=2, sort_keys=True)+"\n").encode()}


def run(verify=False):
    for path, payload in calculate().items():
        if verify:
            if payload != path.read_bytes():
                raise ValueError(f"Check {path.name}")
        else:
            path.write_bytes(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
    print("55 mapped outcrop symbols, no ash-section assignments")
