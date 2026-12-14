"""Classify fixed geographic predictions using only geometry retained in each training set."""
import argparse
import csv
import gzip
from hashlib import sha256
from itertools import combinations
import json
from math import isclose, isfinite, log
from pathlib import Path
from statistics import fmean

import numpy as np
import pandas as pd
from pyproj import Geod
import shapely

from src.Laea import make_laea_transform
from .field_validation import input_kinds

STUDY = Path(__file__).resolve().parents[2] / "comparisons/wrapped-angular-covariance/calibration"
GEOD = Geod(ellps="WGS84")
STRATA = ("inside", "lateral", "radial")
METRICS = ("nll", "log_ratio", "absolute_log_ratio", "coverage50", "coverage95",
           "below_lower", "above_upper")


def geometry(lonlat, vent, train, test):
    """Distances use WGS84 geodesics. The hull uses the same plane as the maps."""
    fwd, _, _ = make_laea_transform(*vent)
    ids = list(train) + list(test)
    if len(set(ids)) != len(ids) or not train or not test:
        raise ValueError("Require nonempty, unique and disjoint training and test rows")
    points = np.array([lonlat[i] for i in ids])
    projected = np.column_stack(fwd.transform(*points.T))
    origin = np.broadcast_to(vent, points.shape)
    radius = GEOD.inv(*origin.T, *points.T)[2] / 1000.
    laea = np.linalg.norm(projected, axis=1)
    n = len(train)
    limit = float(radius[:n].max())
    planar_limit = float(laea[:n].max())
    if not np.isfinite(projected).all() or not np.isfinite(radius).all():
        raise ValueError("Nonfinite survey coordinates")
    hull = shapely.convex_hull(shapely.multipoints(projected[:n]))
    gaps = shapely.distance(hull, shapely.points(projected[n:]))
    details = {}
    for k, row_id in enumerate(test):
        beyond = bool(radius[n+k] > limit)
        # The hull is closed. Ignore sub-micrometre offsets due to arithmetic.
        group = "radial" if beyond else ("lateral" if gaps[k] > 1e-9 else "inside")
        details[row_id] = dict(
            stratum=group, radius_km=radius[n+k], farthest_train_km=limit, to_hull_km=gaps[k],
            radial_disagreement=int(beyond != bool(laea[n+k] > planar_limit)),
        )
    return details


def score(row, actual):
    cdf, median, value = (float(row[k]) for k in ("cdf", "bed_median_cm", "log_score"))
    if (not 0 <= cdf <= 1 or not isfinite(value)
            or not 0 < median < np.inf or not 0 < actual < np.inf):
        raise ValueError("Invalid predictive distribution or measured thickness")
    error = log(median) - log(actual)
    return dict(nll=-value, log_ratio=error, absolute_log_ratio=abs(error),
                coverage50=int(.25 <= cdf <= .75), coverage95=int(.025 <= cdf <= .975),
                below_lower=int(cdf < .025), above_upper=int(cdf > .975))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_pairs(slug, measured, distal, expected):
    """Recompute the two sets of weights without data-frame joins or raw forecast reordering."""
    if not distal or len(distal) != int(expected["measured"]) or set(distal) - measured.keys():
        raise ValueError(f"Outer measurement counts do not match at {slug}")
    blocks = {measured[i]["fold"] for i in distal}
    for field in ("nll", "coverage50", "coverage95"):
        for design, rows in (("distal", distal), ("geographic", measured)):
            key = f"{field}_{design}"
            per_block = [fmean(rows[i][field] for i in distal if measured[i]["fold"] == block)
                         for block in blocks]
            for column, value in [(key, fmean(per_block)), ("site_" + key, fmean(rows[i][field] for i in distal))]:
                if not isclose(float(expected[column]), value, abs_tol=1e-9, rel_tol=1e-9):
                    raise ValueError(f"Different paired {column} at {slug}")


def fixed_case(root, record, expected, inventory):
    slug = record["slug"]
    path = root / "data" / record["file"]
    packet = root / "eruptions" / slug / "results/wrapped-angular-covariance"
    forecast, splits = packet / "heldout.csv.gz", packet / "partitions.json"
    for f, key in [(path, "input"), (forecast, "predictions"), (splits, "partitions")]:
        if sha256(f.read_bytes()).hexdigest() != expected[key + "_sha256"]:
            raise ValueError(f"Use the fixed 29-eruption edition for {f}")
    raw = dict(enumerate(read_csv(path), 2))
    kinds = input_kinds(path.read_bytes())
    coords = {i: (float(raw[i]["Lon"]), float(raw[i]["Lat"])) for i in kinds}
    vents = {(float(r["Vent Lon"]), float(r["Vent Lat"])) for r in raw.values()
             if r.get("Vent Lon") and r.get("Vent Lat")}
    vent, = vents
    groups = {}
    folds = json.loads(splits.read_text())
    for name, fold in folds.items():
        if name.startswith("geographic-"):
            k = int(name.split("-")[1])
            for i, values in geometry(coords, vent, fold["train"], fold["test"]).items():
                if i in groups:
                    raise ValueError(f"Repeated geographic holdout at {slug} row {i}")
                groups[i] = dict(eruption=slug, row_id=i, fold=k, **values)
    if groups.keys() != kinds.keys():
        raise ValueError(f"Incomplete geographic partition at {slug}")
    seen, measured, distal = set(), {}, {}
    with gzip.open(forecast, "rt", newline="") as stream:
        for pred in csv.DictReader(stream):
            design, k, i = pred["design"], int(pred["fold"]), int(pred["row_id"])
            if design not in {"geographic", "distal"}:
                continue
            if ((design, i) in seen or i not in folds[f"{design}-{k}"]["test"]
                    or pred["kind"] != kinds[i][0]):
                raise ValueError(f"Wrong holdout identity at {slug} row {i}")
            seen.add((design, i))
            if kinds[i] != ("point", False):
                continue
            metrics = score(pred, float(raw[i]["Thickness"]))
            if design == "geographic":
                measured[i] = dict(**groups[i], **metrics)
            else:
                distal[i] = metrics
    for k, fold in inventory.items():
        rows = [row for row in measured.values() if row["fold"] == k]
        if (len(rows) != int(fold["measured"])
                or sum(r["stratum"] == "radial" for r in rows) != int(fold["measured_beyond"])):
            raise ValueError(f"Geodesic census disagrees at {slug} fold {k}")
    if {k for k in inventory} != {r["fold"] for r in groups.values()}:
        raise ValueError(f"Fold inventory disagrees for {slug}")
    check_pairs(slug, measured, distal, expected)
    return [measured[key] for key in sorted(measured)]


def aggregate(rows):
    """Descriptive means. Paired differences hold the eruption and training rows fixed."""
    metrics = list(METRICS)
    keys = ["eruption", "coordinate_group", "fold"]
    branches = {}
    averages, deltas = [], []
    for kind in STRATA:
        data = rows.loc[rows.stratum == kind]
        blocks = data.groupby(keys)[metrics].mean()
        branches[kind] = blocks
        cases = blocks.groupby(level="eruption").mean()
        for unit, values in (("site", data[metrics]), ("eruption", cases)):
            averages.append(dict(stratum=kind, weights=unit, observations=len(data), folds=len(blocks),
                                 eruptions=len(cases), **values.mean().to_dict()))
    for first, second in combinations(STRATA, 2):
        a, b = branches[first], branches[second]
        common = a.index.intersection(b.index)
        difference = b.loc[common] - a.loc[common]
        cases = difference.groupby(level=["eruption", "coordinate_group"]).mean()
        groups = cases.groupby(level="coordinate_group").mean()
        loo = (groups.sum() - groups) / (len(groups) - 1) if len(groups) > 1 else groups * np.nan
        for key in METRICS:
            deltas.append(dict(first=first, second=second, metric=key, common_folds=len(common),
                               eruptions=len(cases), shared_groups=len(groups), delta_case=cases[key].mean(),
                               delta_group=groups[key].mean(), min_drop_group=loo[key].min(),
                               max_drop_group=loo[key].max()))
    return pd.DataFrame(averages), pd.DataFrame(deltas)


def run(root, output):
    field = STUDY / "field"
    pairs = {r["eruption"]: r for r in read_csv(field / "outer-pairs.csv")}
    records = {r["slug"]: r for r in json.loads((root / "data/datasets.json").read_text())["datasets"]}
    if pairs.keys() != records.keys():
        raise ValueError("The case list differs from the fixed edition")
    inventory = read_csv(field / "folds.csv")
    group = {r["eruption"]: r["coordinate_group"] for r in read_csv(STUDY / "overlap/groups.csv")}
    rows = []
    for slug in sorted(records):
        checks = {int(r["fold"]): r for r in inventory if r["eruption"] == slug and r["design"] == "geographic"}
        case = fixed_case(root, records[slug], pairs[slug], checks)
        rows.extend(dict(**row, coordinate_group=group[slug]) for row in case)
    sites = pd.DataFrame(rows)
    means, changes = aggregate(sites)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (("sites", sites), ("coverage", means), ("changes", changes)):
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.12g", lineterminator="\n")
    print(f"Checked {len(sites)} measurements and {sum(int(r['measured']) for r in pairs.values())} pairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output)
