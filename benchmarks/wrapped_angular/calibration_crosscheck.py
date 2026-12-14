"""Reproduce every prospective score independently, only after the complete receipt gate."""

import argparse
from collections import defaultdict
import csv
from io import BytesIO
from itertools import product
import json
from math import fsum, isfinite, isnan
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import calibration_crosscheck_rows as audit
from .calibration_checkpoint import require_complete
from .calibration_inputs import read
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, write_json

MODES = ("local-direction", "normalized-transport", "tapered-advection")
ARMS = ("inspected", "detected", "count-control", "capped", "random", "sector", "truncated")
SAMPLING = (
    ("detected", "inspected"), ("detected", "count-control"), ("capped", "inspected"),
    ("random", "inspected"), ("sector", "random"), ("truncated", "random"),
)
COLUMNS = (
    "covered", "abs_log_error", "log_error", "interval_score", "log_width", "tail_error", "iou_1",
    "coverage95", "passed", "iou_0.5", "iou_8", "iou_32", "draw_abs_log_error",
)
KEYS = {
    "trials": ("shape", "seed", "arm", "mode"),
    "pairs": ("effect", "shape", "seed", "arm", "mode", "control"),
    "summary": ("mode", "arm", "subset"),
    "contrasts": ("effect", "mode", "arm", "control", "subset"),
}
COUNTS = {"trials": 252, "pairs": 384, "summary": 42, "contrasts": 64}
ATOL, RTOL = 1.e-10, 1.e-9


def guarded_records(release):
    """Check the complete roster before opening any table or reconstructing a single score."""
    require_complete(release, release=True)
    paths = ["inputs.npz"]+[mode+".zip" for mode in MODES]+[name+".csv" for name in KEYS]
    signatures = {name: digest(release/name) for name in paths}
    records, xy, weights = read(release/"inputs.npz")
    inputs = {name: data for name, _, _, _, data in records}
    require(len(inputs) == 84, "Missing challenge survey")
    results = []
    for mode in MODES:
        with ZipFile(release/(mode+".zip")) as package:
            for shape, seed, arm in product(audit.PULSES, audit.SEEDS, ARMS):
                name = f"{shape}-{seed}-{arm}"
                receipt = json.loads(package.read(name+".json"))
                with np.load(BytesIO(package.read(name+".npz")), allow_pickle=False) as arrays:
                    values = audit.forecast(shape, seed, inputs[name], receipt, arrays, xy, weights)
                results.append(dict(shape=shape, seed=seed, arm=arm, mode=mode, **values))
    return signatures, results


def paired(trials):
    data = {(x["shape"], x["seed"], x["arm"], x["mode"]): x for x in trials}
    require(len(data) == len(trials) == COUNTS["trials"], "Missing or duplicate challenge fit")

    def row(effect, left, right):
        if effect == "transport":
            require(left["survey_sha256"] == right["survey_sha256"], "Unmatched comparison")
        control = right["mode"] if effect == "transport" else right["arm"]
        name = {key: left[key] for key in KEYS["trials"]}
        return dict(**name, effect=effect, control=control, both_pass=left["passed"]*right["passed"],
                    **{"delta_"+key: left[key]-right[key] for key in COLUMNS})

    for shape, seed in product(audit.PULSES, audit.SEEDS):
        for mode, (arm, baseline) in product(MODES, SAMPLING):
            yield row("sampling", data[shape, seed, arm, mode], data[shape, seed, baseline, mode])
        for arm, mode in product(ARMS, MODES[1:]):
            yield row("transport", data[shape, seed, arm, mode], data[shape, seed, arm, MODES[0]])


def averages(rows, kind):
    names = KEYS[kind][:-1]
    delta = kind == "contrasts"
    mark = "both_pass" if delta else "passed"
    columns = tuple("delta_"+k if delta else k for k in COLUMNS)
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in names)].append(row)
    require(len(groups)*2 == COUNTS[kind], "Wrong number of comparison groups")
    for key, items in groups.items():
        blocks = {(row["seed"], row["shape"]) for row in items}
        require(len(blocks) == len(items) == 12, "Missing or duplicated comparison block")
        for subset in ("all", "converged"):
            active = [x for x in items if subset == "all" or x[mark]]
            count = len(active)
            values = {col: fsum(x[col] for x in active)/count if count else np.nan for col in columns}
            yield dict(**dict(zip(names, key, strict=True)), subset=subset, blocks=count, **values)


def indexed(rows, key):
    result = {}
    for data in rows:
        item = tuple(str(data[name]) for name in KEYS[key])
        require(item not in result, f"Duplicate {key} ID")
        result[item] = data
    return result


def discrepancy(expected, value):
    """IDs, counts and flags are exact. Empty converged groups require blank entries."""
    if isinstance(expected, str):
        return 0., float(expected != value), expected == value
    if value == "":
        return 0., float(not isnan(expected)), isnan(expected)
    observed = float(value)
    if not (isfinite(observed) and isfinite(expected)):
        return np.inf, np.inf, False
    error = abs(observed-expected)
    if isinstance(expected, (int, np.integer)):
        return error, float(error != 0.), error == 0.
    ratio = error/(ATOL+RTOL*abs(expected))
    return error, ratio, ratio <= 1.


def compare(key, controls, received):
    expected = indexed(controls, key)
    original = indexed(received, key)
    require(expected.keys() == original.keys() and len(original) == COUNTS[key],
            f"Different {key} membership")
    columns = sorted(set(next(iter(expected.values())))-set(KEYS[key]))
    rows, failures = [], []
    for name in columns:
        abserr = ratio = 0.
        fail = missing = 0
        for source_id, values in expected.items():
            provided = original[source_id]
            require(values.keys() == provided.keys(), f"Different {key} score columns")
            actual, wanted = provided[name], values[name]
            absolute, relative, passed = discrepancy(wanted, actual)
            abserr = max(abserr, absolute)
            ratio = max(ratio, relative)
            missing += int(actual == "")
            if not passed:
                fail += 1
                failures.append(dict(table=key, row="|".join(source_id), column=name, recorded=actual,
                                     independent=wanted))
        rows.append(dict(table=key, column=name, rows=len(original), empty=missing, failures=fail,
                         max_absolute=abserr, max_tolerance_fraction=ratio))
    return rows, failures


def results(release):
    sources, trials = guarded_records(release)
    matched = list(paired(trials))
    recalculated = dict(trials=trials, pairs=matched,
                        summary=averages(trials, "summary"), contrasts=averages(matched, "contrasts"))
    summary, failures = [], []
    for key, table in recalculated.items():
        with (release/(key+".csv")).open(encoding="utf-8", newline="") as source:
            checks, changes = compare(key, table, csv.DictReader(source))
        summary.extend(checks)
        failures.extend(changes)
    require(sources == {path: digest(release/path) for path in sources}, "Files changed during audit")
    return sources, summary, failures


def report(release, output, verify=False):
    sources, summary, failures = results(release)
    if not verify:
        output.mkdir(parents=True, exist_ok=True)
    files = {}
    names = ("table", "row", "column", "recorded", "independent")
    for filename, records, columns in (("scores.csv", summary, tuple(summary[0])),
                                       ("differences.csv", failures, names)):
        path = output/filename
        if verify:
            with path.open(encoding="utf-8", newline="") as source:
                archived = list(csv.DictReader(source))
            require(len(archived) == len(records), "Changed audit size")
            for row, expected in zip(archived, records, strict=True):
                # At small tolerances different machines can report different last-bit discrepancies.
                for k in set(columns)-{"max_absolute", "max_tolerance_fraction"}:
                    require(row[k] == str(expected[k]), "Changed independent scoring decision")
        else:
            with path.open("w", encoding="utf-8", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=columns, lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
        files[filename] = digest(path)
    scripts = [Path(__file__), Path(audit.__file__)]
    header = dict(sources=sources, scripts={p.name: digest(p) for p in scripts}, counts=COUNTS,
                  failures=len(failures), atol=ATOL, rtol=RTOL, files=files, rim=audit.RIM, axis=audit.AXIS)
    path = output/"receipt.json"
    if not verify:
        write_json(path, header)
    old = json.loads(path.read_text())
    for k in ("rim", "axis"):
        require(abs(old.pop(k)-header.pop(k)) < 1.e-10, "Changed independently integrated surface")
    require(old == header, "Changed score receipt")
    require(not failures, f"Investigate {len(failures)} differing score entries")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=STUDY/"synthetic")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    rows = report(args.release, args.output, args.verify)
    print("Independently verified", sum(COUNTS.values()), "rows and", sum(r["rows"] for r in rows), "entries")
