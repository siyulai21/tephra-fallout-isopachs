"""St Vincent U1 and U2 descriptive comparison on the archived holdouts. No refit."""
from __future__ import annotations

import argparse
import csv
from io import StringIO
from collections import Counter, defaultdict
from hashlib import sha256
import math
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.sparse.csgraph import connected_components

from benchmarks import st_vincent_weights as weights
from benchmarks.st_vincent_geographic_sources import OUT, SOURCE_HASH, path, verify
from benchmarks.wrapped_angular import idw_control as idw
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.core.validation import automatic_buffer
from src.empirical_isopach.models.wrapped_angular.validation import partitions

METHODS = ("bed", "primary", "arithmetic", "geometric", "constant")
VARS = ("negative_log_score", "cover95", "cover50", "obs_low", "obs_high",
        *(m+"_"+k for m in METHODS for k in ("log_abs", "log_bias")))
WEIGHTS = ("fold", "row", "location", "component")
FLAGS = {
    "28": ("U1", {28}), "29": ("U1", {29}), "48": ("U2", {48}),
    "71-77": ("U2", set(range(71, 78))), "7-27": ("U2", {7, 27}),
    "11-16": ("both", {11, 16}), "23-24": ("both", {23, 24}),
    "repeat": ("both", {36, 37, 40, 41}), "coast": ("both", {4, 76}),
    "surfaces": ("both", {3, 20, 32}),
}
GROUP_LIMIT_M = 250


def identifiers(ids):
    return "|".join(str(v) for v in sorted(ids))


def sample_num(site):
    return int(site.code.split("-")[-1])


def location(site):
    return (site.lon, site.lat)


def agree(a, b):
    if not math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11):
        raise ValueError(f"Discrepant score {a} and {b}")


def angular_support(bearing, training_bearings):
    """The two sides of a circular gap and direct angular separation in degrees."""
    clockwise = (np.asarray(training_bearings)-bearing) % 360
    counter = (-clockwise) % 360
    nearest = np.minimum(clockwise, counter)
    return dict(clockwise_deg=float(clockwise.min()), anticlockwise_deg=float(counter.min()),
                gap_deg=float(clockwise.min()+counter.min()), nearest_deg=float(nearest.min()),
                within15=int((nearest <= 15).sum()), within45=int((nearest <= 45).sum()))


def proximity(sites, limit_m):
    """Describe linked components within each fitted unit before any masking."""
    ids = list(sites)
    lonlat = np.array([location(sites[k]) for k in ids])
    distances = np.array([idw.distances(xy, lonlat) for xy in lonlat])
    edges = distances <= limit_m
    if not np.array_equal(edges, edges.T):
        raise ValueError("Asymmetric connection at the stated cutoff")
    n, labels = connected_components(edges, directed=False)
    result, near = {}, {}
    for label in range(n):
        idx = labels == label
        group = [k for i, k in enumerate(ids) if idx[i]]
        nums = sorted(sample_num(sites[j]) for j in group)
        info = dict(component=nums[0], component_members=identifiers(nums), size=len(group),
                    diameter_m=float(distances[idx][:, idx].max()))
        for k in group:
            result[k] = info
    for i, key in enumerate(ids):
        near[key] = {ids[j]: float(distances[i, j]) for j in np.flatnonzero(edges[i]) if i != j}
    return result, near


def row_scores(observed, cdf, log_score, forecasts):
    if not 0 <= cdf <= 1 or not math.isfinite(log_score) or not observed > 0:
        raise ValueError("Invalid target or observation score")
    metrics = dict(cdf=cdf, negative_log_score=-log_score,
                   cover95=int(.025 <= cdf <= .975), cover50=int(.25 <= cdf <= .75),
                   obs_low=int(cdf < .025), obs_high=int(cdf > .975))
    for method in METHODS:
        median = forecasts[method+"_cm"]
        if not 0 < median < math.inf:
            raise ValueError("Non-positive or non-finite forecast")
        value = math.log(median)-math.log(observed)
        metrics[method+"_cm"] = median
        metrics[method+"_log_bias"] = value
        metrics[method+"_log_abs"] = abs(value)
    return metrics


def metrics(rows, weighting):
    """Fold averages for publication checks. Row, location and component versions are separate."""
    grouped = defaultdict(list)
    for r in rows:
        if weighting == "location":
            key = r["lon"], r["lat"]
        elif weighting == "row":
            key = r["row_id"]
        else:
            key = r[weighting]
        grouped[key].append(r)
    if not grouped:
        return dict(n=0, groups=0, misses=0, **{k: "" for k in VARS})
    values = {k: fmean(fmean(v[k] for v in batch) for batch in grouped.values()) for k in VARS}
    return dict(n=len(rows), groups=len(grouped), misses=sum(1-r["cover95"] for r in rows), **values)


def check_receipt(summary, published):
    for field, key in (("cover95", "coverage95_exact"), ("cover50", "coverage50_exact"),
                       ("negative_log_score", "negative_log_score")):
        agree(summary[field], published[key])


def buffer_record(unit, computed, attempts):
    """Keep the checked diagnostic values from the first independent replay.

    The fits archive exact train and test IDs. Distances were reconstructed
    from the coordinates later. Allow a micrometre of projection variability
    only in the summary. Every membership comparison below remains exact.
    """
    km = {"U1": 0.5697454819174186, "U2": 0.5931836874176464}[unit]
    record = [{"fraction": 1.0, "buffer_km": km, "feasible": True}]
    if (len(attempts) != 1 or attempts[0] != {**record[0], "buffer_km": computed}
            or not math.isclose(computed, km, rel_tol=0.0, abs_tol=1e-9)):
        raise ValueError("Different projected buffer or feasibility")
    return km, record


def masks(unit, case):
    """Regenerate the current geometry to check identities. Use only recorded training rows."""
    data, meta = read_observations(path(unit))
    if (meta["input_sha256"] != case["input_sha256"] or
            list(meta["vent_lonlat"]) != case["vent_lonlat"]):
        raise ValueError("Different intake or reference")
    buffer, result = automatic_buffer(data)
    saved = {(v["design"], v["fold"]): v for v in case["slots"]}
    if len(saved) != sum(idw.SLOTS.values()):
        raise ValueError("Missing validation slot")
    for design in idw.SLOTS:
        for k, train, test in partitions(data, meta, path(unit), design):
            archive = saved[design, k]
            if train is None:
                if archive["status"] != "absent" or len(test.row_ids):
                    raise ValueError("Unexpected unfilled slot")
                continue
            if (archive["train"] != list(train.row_ids) or
                    [item[0] for item in archive["forecasts"]] != list(test.row_ids)):
                raise ValueError("Current geometry differs from the signed masks")
    return buffer_record(unit, float(buffer), result["attempts"])


def scenario_flags(unit, number):
    return "|".join(key for key, (scope, samples) in FLAGS.items()
                    if scope in ("both", unit) and number in samples)


def diagnose(unit, case, neighbours):
    sites, skipped = idw.parse_sites(path(unit).read_bytes())
    if skipped or any(r.kind != "measured" for r in sites.values()):
        raise ValueError("This study assumes exclusively measured point targets")
    buffer, attempts = masks(unit, case)
    origin = case["vent_lonlat"]
    forward = idw.make_laea_transform(*origin)[0]
    az = {key: idw.GEOD.inv(*origin, *location(s))[0] % 360 for key, s in sites.items()}
    components, edges = proximity(sites, GROUP_LIMIT_M)
    predictions, slots = [], []
    seen = set()
    for slot in case["slots"]:
        design, fold = slot["design"], slot["fold"]
        group = dict(unit=unit, design=design, fold=fold)
        active = slot["status"] != "absent"
        train = slot.get("train", [])
        targets = [r[0] for r in slot.get("forecasts", [])]
        if active and (not train or not targets or set(train) & set(targets)):
            raise ValueError("Unexpected training set")
        removed = sorted(set(sites)-set(train)-set(targets)) if active else []
        angles = [az[k] for k in train]
        station_ids = {sample_num(sites[k]) for k in train}
        rows = []
        training = [sites[k] for k in train]
        controls = idw.support_rows(training, [sites[k] for k in targets], origin, forward)
        for record, local in zip(slot.get("forecasts", []), controls, strict=True):
            key, log_score, cdf, primary, bed = record
            if (design, key) in seen:
                raise ValueError("Repeated prediction within a design")
            seen.add((design, key))
            s = sites[key]
            local = weights.replay(s, training, local, neighbours.pop((design, fold, s.code)))
            number = sample_num(s)
            cluster = components[key]
            members = set(map(int, cluster["component_members"].split("|")))
            source = dict(row_id=key, sample=number, id=s.code, lon=s.lon, lat=s.lat,
                          observed_cm=s.depth, decision_test=scenario_flags(unit, number))
            angular = angular_support(az[key], angles)
            adjacent = set(edges[key]) & set(train)
            context = dict(
                bearing_deg=az[key], train=len(train), **angular, **cluster,
                component_train=len(members & station_ids), neighbours250=len(edges[key]),
                train_within250=len(adjacent), near_training=identifiers(sample_num(sites[i]) for i in adjacent),
                **{k: v for k, v in local.items() if not k.endswith("_cm")},
            )
            loss = row_scores(s.depth, cdf, log_score, dict(local, primary_cm=primary, bed_cm=bed))
            rows.append(dict(**group, status=slot["status"], **source, **context, **loss))
        values = metrics(rows, "row")
        if active:
            receipt, = (d for d in case["validation"][design]["folds"] if d["fold"] == fold)
            if receipt["sites"] != len(targets):
                raise ValueError("Incorrect test count")
            check_receipt(values, receipt)
        slots.append(dict(**group, status=slot["status"], reason=slot["reason"], buffer_km=buffer,
                          train=len(train), test=len(targets), masked=len(removed) if active else "",
                          train_samples=identifiers(station_ids),
                          test_samples=identifiers(sample_num(sites[k]) for k in targets),
                          masked_samples=identifiers(sample_num(sites[k]) for k in removed),
                          **values))
        predictions.extend(rows)
    groups = {(r["design"], r["sample"]): r for r in predictions}
    for design in ("geographic", "quadrants"):
        if len([k for k in groups if k[0] == design]) != len(sites):
            raise ValueError("Not all measurements tested once")
    return predictions, slots, attempts


def strata(rows):
    """Mutually exclusive levels within each dimension, with explicit empty groups."""
    for field, levels in (("radial", ("below", "inside", "beyond")),
                          ("hull", ("inside", "outside", "undefined"))):
        for level in levels:
            yield field, level, [r for r in rows if r[field] == level]
    groups = {
        "angle15": lambda r: r["within15"] == 0,
        "angle45": lambda r: r["within45"] == 0,
        "radius_lt_4km": lambda r: r["radius_m"] < 4000,
        "linked": lambda r: r["size"] > 1,
        "component_training_overlap": lambda r: r["component_train"] > 0,
        "training_neighbour_250m": lambda r: r["train_within250"] > 0,
        "decision_test": lambda r: bool(r["decision_test"]),
    }
    for dim, select in groups.items():
        for active in (True, False):
            if dim.startswith("angle"):
                level = "empty" if active else "occupied"
            else:
                level = "yes" if active else "no"
            yield dim, level, [r for r in rows if select(r) == active]


def reduction_cases(rows):
    for mode, key in (("fold", "fold"), ("component", "component")):
        for tag in sorted({r[key] for r in rows}):
            omitted = [r for r in rows if r[key] == tag]
            kept = [r for r in rows if r[key] != tag]
            for weighting in ("row", "fold"):
                yield dict(omit=mode, label=tag, deleted=identifiers(r["sample"] for r in omitted),
                           weighting=weighting, **metrics(kept, weighting))


def pack(rows, cases):
    balanced, grouped, omissions = [], [], []
    for unit, case in cases.items():
        for design in idw.SLOTS:
            picked = [r for r in rows if r["unit"] == unit and r["design"] == design]
            base = dict(unit=unit, design=design)
            for weighting in WEIGHTS:
                total = metrics(picked, weighting)
                if weighting == "fold":
                    check_receipt(total, case["validation"][design])
                balanced.append(dict(**base, weighting=weighting, **total))
            for dimension, tag, sample in strata(picked):
                grouped.append(dict(**base, dimension=dimension, group=tag,
                                    **metrics(sample, "row")))
            for data in reduction_cases(picked):
                omissions.append(dict(**base, **data))
    return balanced, grouped, omissions


def number_set(encoded):
    return set(map(int, encoded.split("|"))) if encoded else set()


def paired(rows, slots):
    """Common test observations only. A shared sample number never implies identical masks."""
    s = {(f["unit"], f["design"], f["fold"]): f for f in slots}
    by_key = {(r["unit"], r["design"], r["sample"]): r for r in rows}
    out = []
    for design in idw.SLOTS:
        ids = [{i for (u, d, i) in by_key if u == unit and d == design} for unit in ("U1", "U2")]
        for i in sorted(ids[0] & ids[1]):
            r1, r2 = (by_key[unit, design, i] for unit in ("U1", "U2"))
            if (r1["lon"], r1["lat"]) != (r2["lon"], r2["lat"]):
                raise ValueError("A common sample identifier moved between units")
            f1, f2 = (s[r["unit"], design, r["fold"]] for r in (r1, r2))
            a, b = (number_set(f["train_samples"]) for f in (f1, f2))
            u, v = (number_set(f["test_samples"]) for f in (f1, f2))
            row = dict(design=design, sample=i, fold_u1=r1["fold"], fold_u2=r2["fold"],
                       same_label=int(r1["fold"] == r2["fold"]), same_train=int(a == b),
                       same_test=int(u == v), train_shared=len(a & b), train_either=len(a | b),
                       train_only_u1=identifiers(a-b), train_only_u2=identifiers(b-a),
                       test_shared=len(u & v), test_either=len(u | v))
            for key in ("observed_cm", "bearing_deg", "radius_m", "nearest_m", "nearest_deg",
                        "bed_cm", "primary_cm", "arithmetic_cm", "geometric_cm", "constant_cm",
                        "bed_log_bias", "bed_log_abs", "negative_log_score", "cover95"):
                row[key+"_u1"], row[key+"_u2"] = r1[key], r2[key]
            out.append(row)
    return out


def matched_southwest(rows):
    """Post-hoc same-target checks behind the subsequent southwest training contrasts."""
    results = []
    candidates = {}
    for unit in ("U1", "U2"):
        unit_rows = [r for r in rows if r["unit"] == unit]
        geo = {r["sample"]: r for r in unit_rows if r["design"] == "geographic"}
        sw = {r["sample"]: r for r in unit_rows if r["design"] == "quadrants" and r["fold"] == 2}
        if set(sw) != {k for k, r in geo.items() if 180 <= r["bearing_deg"] < 270}:
            raise ValueError("Mismatch of the geographic definition of southwest")
        candidates[unit] = geo, sw
    common = set(candidates["U1"][1]) & set(candidates["U2"][1])
    for unit, (geo, sw) in candidates.items():
        targets = {"own_SW": set(sw), "common_SW": common,
                   "own_SW_geographic0": {k for k in sw if geo[k]["fold"] == 0}}
        for group, samples in targets.items():
            for design, source in (("geographic", geo), ("quadrants", sw)):
                selected = [source[k] for k in sorted(samples)]
                results.append(dict(unit=unit, group=group, design=design, samples=identifiers(samples),
                                    **metrics(selected, "row")))
    return results


def volumes(cases):
    out = []
    for unit, case in cases.items():
        v = case["volumes"]
        q25, q50, q75 = v["pointwise_map_integrals_km3"]
        lo, hi = v["draw_interval_95_km3"]
        if v["map_quantile_probabilities"] != [.25, .5, .75] or not 0 < q25 <= q50 <= q75:
            raise ValueError("Unexpected quantile convention")
        for r in v["bulk_methods"]:
            power = r["method"] == "power law"
            if power and r["diverges"] != str(r["exponent"] <= 2):
                raise ValueError("Inconsistent infinite-plane extrapolation")
            if r["method"] == "whole-Earth integration":
                agree(r["km3"], v["direct_grid_km3"])
            out.append(dict(
                unit=unit, method=r["method"], screen=r["screen"], selected=r["principal"],
                ranks=r["ranks"], method_km3=r["km3"], distal_km3=r["distal_km3"],
                power_exponent=r["exponent"], infinite_tail_diverges=r["diverges"],
                method_over_direct_grid=r["km3"]/v["direct_grid_km3"],
                direct_grid_km3=v["direct_grid_km3"], q25_map_km3=q25, median_map_km3=q50,
                q75_map_km3=q75, draw_025_km3=lo, draw_975_km3=hi,
                grid_passed=v["grid_passed"], integration_passed=v["integral_passed"],
                max_refinement=max(v["relative_refinement"]), draw_checks_passed=v["draw_checks_passed"],
            ))
    return out


def encode(rows):
    return idw.csv_bytes([
        {k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v for k, v in r.items()}
        for r in rows
    ])


# The original tables retain every printed digit. Only recomputed, derived
# geometry may vary in the final places across builds of the geodesic library.
GEOMETRY_TABLES = {
    "support.csv": "f9bb84c4447031aba5e41d3af7dd7878a83d02738fd6f88ee1e462f82f9d0699",
    "predictions.csv": "7c508921cc356b10246d59c7c0db9bc5bbd1aae80231935db7bfb8eb965df4fe",
    "common-sites.csv": "beb00a155acfc7e8f0a0a43786108222b2a11f71ddda66a43098a01043d5c1d6",
}
DISTANCES = {"radius_m", "nearest_m", "last_m", "diameter_m", "training_min_m", "training_max_m"}
ANGLES = {"bearing_deg", "clockwise_deg", "anticlockwise_deg", "gap_deg", "nearest_deg"}


def verify_geometry_csv(original, rebuilt):
    """Compare all cells in order, with absolute tolerances in m and degrees."""
    a, b = [csv.reader(StringIO(data.decode("utf-8"))) for data in (original, rebuilt)]
    header = next(a)
    if next(b) != header or len(set(header)) != len(header):
        raise ValueError("Different geometry columns")
    for i, (left, right) in enumerate(zip(a, b, strict=True), 2):
        for label, x, y in zip(header, left, right, strict=True):
            if x == y:
                continue
            key = label.removesuffix("_u1").removesuffix("_u2")
            limit = 1e-6 if key in DISTANCES else 1e-9 if key in ANGLES else None
            if limit is None or not abs(float(x)-float(y)) <= limit:
                raise ValueError(f"Different row {i}, {label}: {x} vs {y}")


def original_geometry(path, payload):
    signature = GEOMETRY_TABLES[path.name]
    if sha256(payload).hexdigest() == signature:
        return payload
    original = path.read_bytes()
    if sha256(original).hexdigest() != signature:
        raise ValueError(f"Changed reference {path.name}")
    verify_geometry_csv(original, payload)
    return original


def build(principal=None):
    cases = verify(principal)
    neighbours = weights.load()
    rows, slots, attempts = [], [], {}
    for unit, case in cases.items():
        observations, folds, trials = diagnose(unit, case, neighbours)
        rows.extend(observations)
        slots.extend(folds)
        attempts[unit] = trials
    if neighbours:
        raise ValueError("Unused interpolation neighbourhoods")
    balanced, grouped, omissions = pack(rows, cases)
    results = {
        "predictions.csv": encode(rows), "folds.csv": encode(slots),
        "weighting.csv": encode(balanced), "groups.csv": encode(grouped),
        "omissions.csv": encode(omissions), "common-sites.csv": encode(paired(rows, slots)),
        "volumes.csv": encode(volumes(cases)), "matched-southwest.csv": encode(matched_southwest(rows)),
    }
    for name in ("predictions.csv", "common-sites.csv"):
        results[name] = original_geometry(OUT / name, results[name])
    record = dict(source_sha256=SOURCE_HASH, buffer_plan=attempts,
                  group_radius_m=GROUP_LIMIT_M,
                  rows={name: data.count(b"\n")-1 for name, data in results.items()},
                  result_sha256={name: sha256(data).hexdigest() for name, data in results.items()})
    results["checks.json"] = idw.serialize(record)
    return results


def run(principal=None, *, write=False):
    tables = build(principal)
    for name, payload in tables.items():
        dest = OUT / name
        if write:
            dest.write_bytes(payload)
        elif payload != dest.read_bytes():
            raise ValueError(f"Rebuilt St Vincent survey diagnostics differ in {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--principal", type=Path, help="Also check the two published unit packets")
    parser.add_argument("--write", action="store_true", help="Rebuild all derivative tables")
    args = parser.parse_args()
    run(args.principal, write=args.write)


if __name__ == "__main__":
    main()
