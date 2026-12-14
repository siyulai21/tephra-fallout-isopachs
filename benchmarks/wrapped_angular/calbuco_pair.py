"""One sealed unit of the Calbuco two-limit sensitivity study (UKRI data)."""

import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import calbuco_qualifiers as design
from . import calbuco_qualifier_fits as fit
from .calbuco_qualifiers import MODE, VENT, legacy, require

PLAN = design.STUDY / "pair/PLAN.md"
DESIGN = "5ccdb2b1ee67775cf9cc10e8aba90fe7493897566e909fda3f2652030a2a7637"
SITES = ("V-Cz.18", "V-CAL002")
PAIRS = tuple(a + b for a, b in product("OUP", repeat=2))
CASES = (*PAIRS, "historical-OO", "historical-PP")
REUSE = {"OO": "signed", "UU": "extra", "historical-OO": "inherited"}


def make_table(blobs, name):
    """Keep the first 205 records fixed. P is a transcription stress only."""
    require("Unknown pair", name in CASES)
    if name in REUSE:
        return blobs[REUSE[name]][0]
    rows = list(csv.DictReader(StringIO(blobs["extra"][0].decode())))
    require("Unexpected station order", tuple(r["EvidenceID"] for r in rows[205:]) == SITES)
    base = rows[:205]
    if name.startswith("historical-"):
        base = list(csv.DictReader(StringIO(blobs["inherited"][0].decode())))
    for assignment, row in zip(name[-2:], rows[205:], strict=True):
        require(
            "Source relation",
            row["Kind"] == "upper_limit" and row["Limit_cm"] == "1" and not row["Thickness"],
        )
        if assignment == "O":
            continue
        if assignment == "P":
            row.update(Thickness="1", Kind="measurement", Limit_cm="")
            row["Reference"] += " Counterfactual point for sensitivity only."
        base.append(row)
    buffer = StringIO(newline="")
    w = csv.DictWriter(buffer, fieldnames=list(base[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(base)
    return buffer.getvalue().encode()


def settings(data):
    axis = legacy.EarthDomain.wgs84(VENT[1]).axis_scale
    continuation = legacy.Continuation.from_training(legacy.DEFAULT_CONTINUATION, data.xy, axis)
    require("Unexpected effective mode", continuation.mode == MODE)
    xy = np.ascontiguousarray(data.xy, dtype="<f8")
    prior = np.ascontiguousarray(continuation.log_shape_prior, dtype="<f8")
    return dict(
        xy_sha256=sha256(xy.tobytes()).hexdigest(),
        axis=float(axis),
        log_shape_prior_sha256=sha256(prior.tobytes()).hexdigest(),
        continuation=json.loads(json.dumps(asdict(continuation), allow_nan=False)),
    )


def check_previous(target, ledger, folder):
    """Align by canonical station geometry, retaining the historical row order on disk."""
    _, old_blob, n = next(item for item in legacy.tables(ledger) if item[0] == "include-flagged-ones")
    original = next(
        row
        for row in design.tab(design.AUDIT / "wrapped-sensitivity.csv")
        if row["scenario"] == "include-flagged-ones"
    )
    require(
        "Historical two-point variant", n == 207 and sha256(old_blob).hexdigest() == original["input_sha256"]
    )
    a, b = design.read_bytes(old_blob, folder).canonical(), target.canonical()
    require("Historical order is ambiguous", len(np.unique(a.xy, axis=0)) == 207)
    for k in (
        "xy",
        "log_value",
        "log_sd",
        "censored",
        "lower_censored",
        "interval_log_upper",
        "reported_minimum",
    ):
        require(
            "Different historical data " + k, np.array_equal(getattr(a, k), getattr(b, k), equal_nan=True)
        )


def prepare(workbooks=None):
    require("Changed design", fit.runs.digest(PLAN) == DESIGN)
    blobs, ledger = design.scenarios(workbooks)
    inputs = {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in CASES:
            blob = make_table(blobs, name)
            data = design.read_bytes(blob, folder)
            placements = name[-2:]
            main = "inherited" if name.startswith("historical-") else "signed"
            first = blobs[main][1]
            design.numerical_identity(data.subset(data.row_ids <= 206), first)
            exact, upper, lower, interval = design.counts(first)
            expected = (exact + placements.count("P"), upper + placements.count("U"), lower, interval)
            require(name + " wrong events", design.counts(data) == expected)
            extra = blobs["extra"][1]
            # The parser sorts spatially. Recover CSV order for the two last rows.
            extra = extra.subset(np.argsort(extra.row_ids))
            ordered = data.subset(np.argsort(data.row_ids))
            indices = [205 + j for j, x in enumerate(placements) if x != "O"]
            require(name + " added site geometry", np.array_equal(ordered.xy[205:], extra.xy[indices]))
            require(
                name + " added depths",
                np.all(ordered.log_value[205:] == 0) and np.all(ordered.log_sd[205:] == 0),
            )
            require(
                name + " reversed relation",
                list(ordered.censored[205:]) == [c == "U" for c in placements if c != "O"],
            )
            inputs[name] = (blob, data)
        check_previous(inputs["historical-PP"][1], ledger, folder)
    reference = settings(inputs["UU"][1])
    for name, (_, data) in inputs.items():
        actual = settings(data)
        if len(data.xy) == 207:
            require("Unexpected change in prior or geometry " + name, actual == reference)
    return inputs, ledger


def identity(name, power, blob, data):
    # Use the original identity format for shared controls. Add a separate
    # provenance section for pair-only fits, without editing the parent code.
    if name in REUSE:
        return fit.identity(REUSE[name], power, blob, data)
    record = fit.identity("signed", power, blob, data)
    record.update(
        case=name, design=DESIGN, pair_code=fit.runs.digest(Path(__file__)), geometry=settings(data)
    )
    return record


def unit(folder, name, power, inputs, ledger, verify):
    if name in REUSE:
        alias = REUSE[name]
        return fit.run(folder, alias, power, {alias: inputs[name]}, ledger, verify)
    args = inputs[name]
    expected = identity(name, power, *args)
    target = folder / f"{name}-p{power}.json"
    if not target.exists():
        require("Missing " + target.name, not verify)
        print("Starting", target.name, flush=True)
        try:
            details = fit.estimate(name, power, args[1], ledger)
            require("Changed fit identity", expected == identity(name, power, *args))
            if name == "historical-PP" and power == 12:
                record = next(
                    r
                    for r in design.tab(design.AUDIT / "wrapped-sensitivity.csv")
                    if r["scenario"] == "include-flagged-ones"
                )
                delta = abs(details["maps"]["quartile_maps_km3"][1] / float(record["median_map_km3"]) - 1)
                details["historical_pp_relative_error"] = delta
                details["passed"] &= delta <= 1e-5
        except Exception as error:
            fit.seal(
                folder,
                target.name,
                dict(identity=expected, passed=False, error=type(error).__name__, reason=str(error)[:500]),
            )
            raise
        fit.seal(folder, target.name, dict(identity=expected, **details))
    record = fit.recover(target, expected)
    print("Verified", target.name, record["maps"]["quartile_maps_km3"], flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--power", type=int, choices=(12, 13), default=12)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workbooks", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    for mode in ("preflight", "run", "verify"):
        group.add_argument("--" + mode, action="store_true")
    options = parser.parse_args()
    if not options.preflight and not options.output:
        parser.error("Supply --output for fitting or verification")
    inputs, ledger = prepare(options.workbooks)
    with fit.using_numerics("accelerated"):
        for name in options.case or CASES:
            if options.preflight:
                stamp = identity(name, options.power, *inputs[name])
                print(name, stamp["events"], stamp["input_sha256"], settings(inputs[name][1])["xy_sha256"])
            else:
                unit(options.output, name, options.power, inputs, ledger, options.verify)


if __name__ == "__main__":
    main()
