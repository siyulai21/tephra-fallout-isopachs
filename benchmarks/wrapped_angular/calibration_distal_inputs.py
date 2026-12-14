"""Reconstruct distal geography and report types from the fixed 61df518 field edition."""

from collections import Counter
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path

from .calibration_distal import ARC, KINDS, bearing_support, broad_groups, endpoint, radial_class, require
from .field_validation import input_kinds


STUDY = Path(__file__).resolve().parents[2]/"comparisons/wrapped-angular-covariance/calibration"
EDITION = "61df518fd05b28c0ea04cea0beaa04af0586c3d4"
CATALOGUE = "22479b413eb0311d014f1c89713550d82758c950da82f6cea6403aec987579e9"
REFERENCES = {
    "distal/PLAN.md": "7aa1b793f01f402426e5ccf789e991c44d7701e51b4607207a50ebc6651d85df",
    "field/folds.csv": "2a1d16f9b8f6ae9157c94b05dec06ba76c64f4f8e7273f98e196587674fdb385",
    "field/outer-pairs.csv": "abccc5578206d9167d5f6e0531a02f7d0c1b9a3747465db09f40c3c2204b8330",
    "overlap/groups.csv": "d2fc23605b7b9c72af5ddd0673e5139c4d23c4f4c2df21db75c1f5f9ebdb4033",
    "overlap/positions.csv": "e30f3d1887bb0e8965cc64d13827b82d89d4c97a346c0a985d72d3f145c8a405",
    "extrapolation/sites.csv": "9adc21bd441e35cafd7db89e5157c1143fafeea7868be37f36b7d256b0703578",
    "../idw-control/balance/slots.csv": "515b1d821644ce260c5be3779a915f57852ee93bcd046159c01a32f0549318a6",
}
MERGE = ("aira-osumi", "sakurajima-anei")
LABELS = {"measurement": "measured", **{k: k for k in KINDS[1:]}}


def signed(file, fingerprint):
    data = file.read_bytes()
    require(sha256(data).hexdigest() == fingerprint, f"Changed historical file {file}")
    return data


def records(raw):
    return list(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))


def reference(name):
    return records(signed(STUDY/name, REFERENCES[name]))


def checked(key, values):
    unique = {key(r): r for r in values}
    require(len(unique) == len(values), "Duplicate historical identity")
    return unique


def inventory():
    signed(STUDY/"distal/PLAN.md", REFERENCES["distal/PLAN.md"])
    receipts = checked(lambda r: r["eruption"], reference("field/outer-pairs.csv"))
    groups = checked(lambda r: r["eruption"], reference("overlap/groups.csv"))
    require(len(receipts) == 29 and set(groups) == set(receipts), "Changed survey membership")
    for name, row in groups.items():
        require(row["input_sha256"] == receipts[name]["input_sha256"], "Changed source group input")
    named = {s: row["named_series"] for s, row in groups.items()}
    merges = [(int(row["position"]), row["eruption"]) for row in reference("overlap/positions.csv")]
    broad = broad_groups(named, merges+[(0, name) for name in MERGE])
    folds = checked(lambda r: (r["eruption"], int(r["fold"])), [
        row for row in reference("field/folds.csv") if row["design"] == "geographic"
    ])
    slots = checked(lambda r: (r["slug"], int(r["fold"])), [
        row for row in reference("../idw-control/balance/slots.csv")
        if row["design"] == "geographic" and row["edition"] == "historical"
    ])
    expected = {(s, k) for s in named for k in range(4)}
    require(set(folds) == expected == set(slots), "Changed geographic folds")
    return receipts, named, broad, folds, slots


def geography(vent, source, ids):
    from pyproj import Geod

    ellipsoid = Geod(ellps="WGS84")
    lon, lat = vent
    geo = {}
    for i in ids:
        x, y = float(source[i]["Lon"]), float(source[i]["Lat"])
        bearing, _, metres = ellipsoid.inv(lon, lat, x, y)
        require(isfinite(metres) and metres >= 0., "Invalid WGS84 distance")
        if metres == 0. or abs(lat) == 90. or (abs((x-lon) % 360.) == 180. and y == -lat):
            bearing = None
        else:
            require(isfinite(bearing), "Undefined training or test bearing")
        geo[i] = metres/1000., bearing
    return geo


def scheduled(fold, ids):
    train, test = fold["train"], fold["test"]
    require(train and test and set(train+test) <= set(ids) and len(set(train+test)) == len(train)+len(test),
            "Expected nonempty, disjoint, unique geographic masks")
    require(sorted(fold["fit"]["training_rows"]) == sorted(train), "Forecast training identities differ")
    return train, test


def report_values(source, kinds):
    reports = {}
    for i, (expected, flagged) in kinds.items():
        kind = "minimum" if flagged else "measurement" if expected == "point" else expected
        require(kind in KINDS, "Unrecognized report type")
        key = {"upper": "Limit_cm", "interval": "Lower_cm"}.get(kind, "Thickness")
        value = float(source[i][key])
        upper = float(source[i]["Upper_cm"]) if kind == "interval" else None
        require(0. < value < float("inf") and (upper is None or value < upper < float("inf")),
                "Invalid reported thickness range")
        reports[i] = dict(kind=kind, report_cm=value, upper_cm=upper)
    return reports


def infer(report, pred, kind):
    require(pred["kind"] == kind, "Forecast does not match report class")
    median, score = float(pred["bed_median_cm"]), float(pred["log_score"])
    values = endpoint(report["kind"], float(pred["cdf"]), score, median, report["report_cm"])
    return dict(**report, bed_median_cm=median, log_score=score, **values)


def support(training, r, az, maximum):
    result = bearing_support(training, r, az, maximum)
    if result["angular_support"] is None:
        return dict(**result, closest_deg=None, nearest_measured_deg=None)
    diffs = [(abs((az-a+180.) % 360.-180.), exact) for t, a, exact in training
             if a is not None and t >= maximum/2]
    closest = min((d for d, _ in diffs), default=None)
    observed = min((d for d, keep in diffs if keep), default=None)
    require(result["angular_support"] == int(closest is not None and closest <= ARC)
            and result["measured_support"] == int(observed is not None and observed <= ARC),
            "Inconsistent bearing extent")
    return dict(**result, closest_deg=closest, nearest_measured_deg=observed)


def read_case(root, record, pin, named, broad):
    slug = record["slug"]
    packet = root/"eruptions"/slug/"results/wrapped-angular-covariance"
    raw = signed(root/"data"/record["file"], pin["input_sha256"])
    source = dict(enumerate(records(raw), 2))
    kinds = input_kinds(raw)
    reports = report_values(source, kinds)
    vents = {(float(r["Vent Lon"]), float(r["Vent Lat"])) for r in source.values()
             if r.get("Vent Lon") and r.get("Vent Lat")}
    require(len(vents) == 1, f"Ambiguous vent at {slug}")
    geo = geography(vents.pop(), source, kinds)
    splits = json.loads(signed(packet/"partitions.json", pin["partitions_sha256"]))
    archive = signed(packet/"heldout.csv.gz", pin["predictions_sha256"])
    forecasts = checked(lambda p: int(p["row_id"]), [
        p for p in records(gzip.decompress(archive)) if p["design"] == "geographic"
    ])
    require(set(forecasts) == set(kinds), f"Incomplete geographic observations at {slug}")
    rows, masks = [], []
    for k in range(4):
        train, test = scheduled(splits[f"geographic-{k}"], kinds)
        training = [(*geo[j], reports[j]["kind"] == "measurement") for j in train]
        maximum = max(t[0] for t in training)
        base = dict(eruption=slug, fold=k, named=named, broad=broad)
        outside = [j for j in train if geo[j][0] >= maximum/2]
        mask = dict(**base, train=len(train), test=len(test), masked=len(kinds)-len(train)-len(test),
                    max_train_km=maximum, at_half_radius=sum(geo[j][0] == maximum/2 for j in train),
                    outer_train=len(outside), outer_measured=sum(reports[j]["kind"] == "measurement" for j in outside))
        for side, ids in (("train", train), ("test", test)):
            counts = Counter(reports[i]["kind"] for i in ids)
            for kind, label in LABELS.items():
                mask[side+"_"+label] = counts[kind]
        masks.append(mask)
        for i in sorted(test):
            pred = forecasts[i]
            require(int(pred["fold"]) == k, f"Wrong fold at {slug} row {i}")
            details = infer(reports[i], pred, kinds[i][0])
            radius, bearing = geo[i]
            rows.append(dict(**base, row_id=i, radius_km=radius, max_train_km=maximum,
                             bearing_deg=bearing, radial=radial_class(radius, maximum),
                             **support(training, radius, bearing, maximum), **details))
    require(len(rows) == len(kinds) and {r["row_id"] for r in rows} == set(kinds),
            f"Repeated test IDs at {slug}")
    return rows, masks


def extract(root, sources):
    receipts, named, broad, _, _ = sources
    catalogue = json.loads(signed(root/"data/datasets.json", CATALOGUE))["datasets"]
    inventory = checked(lambda row: row["slug"], catalogue)
    require(set(inventory) == set(receipts), "Changed catalogue")
    site_rows, mask_rows = [], []
    for name in sorted(receipts):
        rows, masks = read_case(root, inventory[name], receipts[name], named[name], broad[name])
        site_rows.extend(rows)
        mask_rows.extend(masks)
    return site_rows, mask_rows
