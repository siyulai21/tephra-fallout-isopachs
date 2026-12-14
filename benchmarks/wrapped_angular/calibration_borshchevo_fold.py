"""Reconstruct the single registered geographical fold and validate its archived prediction table."""

import csv
import gzip
import json
from math import isclose, isfinite
import numpy as np
import pandas as pd

from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular import fitting, report, validation

from . import calibration_borshchevo_source as source
from .calibration_borshchevo_probability import CDF_ERROR
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, survey_hash

INPUT = "data/inputs/campanian-ignimbrite-occurrence-review-fitting.csv"
LOCATION = "eruptions/campanian-ignimbrite/results/wrapped-angular-covariance"
CROSSWALK = "campanian/crosswalk.csv"
FOLD = "geographic-3"
ROW, ORIGIN = 122, (39.122, 51.343)
IDENTITY = {
    INPUT: "ee05d686ae8f320b5f6becf8412bf205b7c1c3cdf3ab5fbd19651d34053aaf1b",
    "report.json": "b31b9a9a0a67abe7a31ff4da186226efedd0fdaa2b88416d68bce6eaba06d41e",
    "partitions.json": "db2c00f1a1885b0e6c83d8367c9be79127acab319293bac7415c69cdaba92aa3",
    "heldout.csv.gz": "4df2bdc193fe3574a13e29efac8ad3609e1c3ba64c4db7c3d1f7927d95900fc3",
    CROSSWALK: "665ee0d6c3f224568f341f0dc3c6673cf52c73e1865d05d6369ab21e6546cb6f",
}
METRICS = ("primary_median_cm", "bed_median_cm", "log_score", "cdf")


def same(actual, expected, name="diagnostics"):
    """Compare all nested diagnostics. IDs, integer counts, strings and flags remain exact."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), f"{name} structure changed")
        for key in expected:
            same(actual[key], expected[key], name+"."+key)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"{name} length changed")
        for i, (left, right) in enumerate(zip(actual, expected)):
            same(left, right, f"{name}[{i}]")
    elif isinstance(expected, float):
        require(isinstance(actual, (float, np.floating)) and isfinite(actual)
                and isclose(actual, expected, rel_tol=1.e-9, abs_tol=1.e-8), f"{name} changed")
    else:
        require(type(actual) is type(expected) and actual == expected, f"{name} changed")


def order(rows, train, test, registered):
    """Reject an absent row, cross-fold contamination, changed masks or a reordering."""
    require(len(rows) == len(set(rows)) == 220 and len(train) == len(set(train)) == 130
            and len(test) == len(set(test)) == 55, "Changed block counts")
    require(set(train).isdisjoint(test) and set(train+test) <= set(rows) and ROW in test,
            "Contaminated Borshchevo partition")
    require(train == registered["train"] == registered["fit"]["training_rows"] and test == registered["test"],
            "Changed partition order")
    omitted = [v for v in rows if v not in set(train+test)]
    require(len(omitted) == 35, "Changed buffer")
    return omitted


def reference(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        records = [r for r in csv.DictReader(stream) if r["design"] == "geographic" and r["fold"] == "3"]
    return [dict(row_id=int(r["row_id"]), kind=r["kind"], **{k: float(r[k]) for k in METRICS})
            for r in records]


def target_check(path, test, held):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [(i, r) for i, r in enumerate(csv.DictReader(stream), 2) if r["EvidenceID"] == "P06-B5"]
    require(len(rows) == 1 and rows[0][0] == ROW, "Ambiguous excavation identifier")
    row = rows[0][1]
    require((float(row["Lon"]), float(row["Lat"])) == ORIGIN and float(row["Thickness"]) == 12.
            and row["Kind"] == "measurement" and not row["Reported_lower_limit_cm"], "Changed B5 reading")
    j = test.row_ids.tolist().index(ROW)
    require(test.log_value[j] == np.log(12.) and not test.censored[j] and not test.reported_minimum[j]
            and test.log_sd[j] == 0., "Unexpected B5 qualifier or error")
    require([r["row_id"] for r in held] == test.row_ids.tolist() and held[j]["kind"] == "point",
            "Changed order in archived forecasts")
    with (STUDY/CROSSWALK).open(encoding="utf-8", newline="") as stream:
        matches = [r for r in csv.DictReader(stream) if r["evidence_id"] == "P06-B5"]
    require(len(matches) == 1 and matches[0]["row_id"] == str(ROW) and matches[0]["fold"] == "3"
            and matches[0]["site_bed"] == "1" and held[j]["cdf"] == float(matches[0]["cdf"]),
            "Changed crosswalk or reported probability")
    return j


def reconstruct(root):
    """Validate the original inputs and masks before any fitting."""
    edition = source.identity()
    paths = {k: root/LOCATION/k for k in ("report.json", "partitions.json", "heldout.csv.gz")}
    paths[INPUT], paths[CROSSWALK] = root/INPUT, STUDY/CROSSWALK
    require({k: digest(p) for k, p in paths.items()} == IDENTITY, "Changed study inputs")
    original = json.loads(paths["report.json"].read_text())
    registered = json.loads(paths["partitions.json"].read_text())[FOLD]
    held = reference(paths["heldout.csv.gz"])
    full, meta = read_observations(paths[INPUT])
    edition["report_engine"] = original["engine_sha256"]
    source.verify_identity(edition)
    require(original["observation_model"] == "all-site"
            and original["input_sha256"] == meta["input_sha256"] == IDENTITY[INPUT]
            and meta["vent_lonlat"] == original["vent_lonlat"]
            and meta["fitting_policy"] == "lower-only-at-reported-minimum-v1"
            and meta["n_minima_fitted_as_measurements"] == 55, "Historical likelihood changed")
    for name in ("partitions.json", "heldout.csv.gz"):
        require(IDENTITY[name] == original["artifacts_sha256"][name], "Mixed report sources")
    selected = [(train, test) for k, train, test in validation.partitions(full, meta, paths[INPUT]) if k == 3]
    require(len(selected) == 1, "Unexpected fold roster")
    train, test = selected[0]
    omitted = order(full.row_ids.tolist(), train.row_ids.tolist(), test.row_ids.tolist(), registered)
    j = target_check(paths[INPUT], test, held)
    folds = [v for v in original["validation"]["geographic"]["folds"] if v["fold"] == 3]
    require(len(folds) == 1 and folds[0]["checks"]["passed"], "Archived numerical check failed")
    lat = meta["vent_lonlat"][1]
    record = dict(**edition, input_sha256=IDENTITY, vent=meta["vent_lonlat"], origin=list(ORIGIN), target_index=j,
                  full_geometry=source.checked_geometry(full, lat), train_geometry=source.checked_geometry(train, lat),
                  historical=registered, held=held, original_summary=folds[0], excluded=omitted,
                  train_sha256=survey_hash(train), test_sha256=survey_hash(test))
    return train, test, record


def compare(predictions, held):
    require(len(predictions) == len(held) == 55, "Wrong historical forecast count")
    results = []
    for new, old in zip(predictions, held, strict=True):
        require(new["row_id"] == old["row_id"] and new["kind"] == old["kind"], "Changed test order or status")
        row = dict(row_id=old["row_id"], kind=old["kind"])
        for key in METRICS:
            x, y = float(new[key]), float(old[key])
            if key.endswith("_cm"):
                require(min(x, y) > 0., "Nonpositive archived median")
                error = float(np.log(x)-np.log(y))
            else:
                error = x-y
            require(abs(error) <= (CDF_ERROR if key == "cdf" else 1.e-8), f"Changed forecast {key}")
            row.update({key: x, "original_"+key: y, "error_"+key: error})
        results.append(row)
    return results


def validate(record):
    """Validate numerical diagnostics and forecast comparisons on generation and replay."""
    source.verify_identity(record)
    source.check_medians(record)
    registered, current = record["historical"], record["replicated"]
    same(current, registered["fit"])
    same(record["summary"], record["original_summary"], "summary")
    require(current["inner_radius_km"] == record["train_geometry"]["inner_radius_km"]
            and current["upwind_variance_by_22_5_deg"] == record["train_geometry"]["upwind_variance"],
            "Training geometry changed during fit")
    require(current["proposed"] == 225792 and current["refined"] == current["retained"] == 2899
            and [x["seed"] for x in current["corrections"]] == [176989, 817849]
            and all(x["power"] == 12 for x in current["corrections"])
            and current["covariance"] == "wrapped" and current["continuation"] == "crosswind-polar"
            and record["effective_support"] == 0. and record["summary"]["checks"]["passed"],
            "Different posterior design or numerical failure")
    rows = compare(record["predictions"], record["held"])
    require([r["row_id"] for r in rows] == registered["test"], "Different test assignment")
    flags = record["minimum"]
    require(len(flags) == len(rows) and all(not flag or row["kind"] == "point"
                                           for flag, row in zip(flags, rows)), "Minimum treated as bound")
    for row, flag in zip(rows, flags):
        row["reported_minimum"] = flag
    return rows


def fit(train, test, record):
    """Fit just the historical training partition once. No scoring quantities enter training."""
    lat = record["vent"][1]
    deposit, posterior, scores, diag = fitting.fit(train, lat, target=test)
    frame = pd.DataFrame(scores)
    summary = report.summarise_folds(frame.assign(design="geographic", fold=3), {FOLD: {"fit": diag}})
    diagnostics = {
        "bed": source.median_diagnostic(posterior.distribution(test.xy, True, test.log_sd),
                                        scores["bed_median_cm"]),
        "regional": source.median_diagnostic(deposit.regional.distribution(test.xy),
                                             scores["primary_median_cm"]),
    }
    record.update(replicated=diag, summary=summary["geographic"]["folds"][0],
                  medians=diagnostics, posterior=source.posterior_digests(posterior),
                  effective_support=source.support(posterior.continuation), minimum=test.reported_minimum.tolist(),
                  predictions=frame.to_dict("records"))
    validate(record)
    require(survey_hash(posterior.data) == record["train_sha256"] == survey_hash(train)
            and survey_hash(test) == record["test_sha256"] and len(posterior.weights) == 8192,
            "Training order, prediction rows or draw count changed")
    return deposit, posterior
