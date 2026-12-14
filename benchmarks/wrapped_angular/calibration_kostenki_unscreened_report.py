"""Recompute fixed posterior comparisons and precision from the saved paired moments."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from . import calibration_kostenki_archive as nominal
from . import calibration_kostenki_report as original
from . import calibration_kostenki_unscreened_precision as method
from .calibration_receipts import require
from .calibration_runs import digest, write_json

INPUTS = ("fit.json", "groups.csv", "moments.npz")
HIGH, LOW = .025, .975


def reference():
    with (nominal.DESTINATION/"survival.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require([float(r["thickness_cm"]) for r in rows] == [1.35, 1.4, 1.45], "Missing original thresholds")
    limits = []
    for name, t in method.CASES:
        row, = (r for r in rows if float(r["thickness_cm"]) == t)
        if name == "single":
            lo = hi = float(row[name])
        else:
            lo, hi = (float(row[name+"_"+side]) for side in ("left", "right"))
        require(0. <= lo <= hi <= 1., "Invalid original estimate")
        limits.append((max(lo-1.e-9, 0.), min(hi+1.e-9, 1.)))
    return np.array(limits)


def planning():
    for power in (18, 19, 20):
        for rate, v in ((.95, .024), (.5, .024), (.95, .002)):
            g, slope = method.planning(2**power, rate, v)
            yield dict(pairs=2**power, mean_ratio=rate, dispersion=v, slope=slope, half_width=g)


def classify(lo, hi):
    require(0. <= lo <= hi <= 1., "Bad probability interval")
    if hi < HIGH:
        return "high"
    if lo > LOW:
        return "low"
    if HIGH < lo and hi < LOW:
        return "covered"
    return "unresolved"


def decisions(lower, upper):
    """A demonstrated crossing requires an actual same-law witness at a common count."""
    require(len(lower) == len(upper) == len(method.CASES)
            and np.all((0. <= lower) & (lower <= upper) & (upper <= 1.)), "Empty limit intersection")
    primary = classify(lower[2], upper[1])
    single = classify(lower[3], upper[3])
    if lower[1] > HIGH and upper[3] < HIGH:
        primary = "depends"
    shifted = method.single_bound(upper[3])
    at_low = "high" if upper[0] < HIGH else "unresolved"
    if lower[0] > HIGH and shifted < HIGH:
        at_low = "depends"
    return [dict(thickness_cm=1.35, single_upper=shifted, source="concavity", single_status=classify(0., shifted),
                 all_averages=at_low, across_rounding="high" if at_low == "high" else "unresolved"),
            dict(thickness_cm=1.4, single_upper=upper[3], source="simulation", single_status=single,
                 all_averages=primary, across_rounding=None)]


def compare(parts, baseline, pairs=method.PAIRS):
    bounds = method.invert(parts)
    require(bounds.denominator > 0., "Zero denominator, every comparison unresolved")
    rate = bounds.denominator/(2*pairs)
    shift = method.cdf_guard(rate)
    require(bounds.mean[0]+1.e-9 >= bounds.mean[1], "Nonmonotone weighted survival")
    lower = np.maximum(0., bounds.lower-method.GUARD)
    upper = np.minimum(1., bounds.upper+method.GUARD)
    order = [2, 3, 1, 0]  # J−(1.4), single, J+(1.4), J+(1.35)
    require(np.all(np.maximum.accumulate(lower[order]) <= upper[order]),
            "Empty common probability intersection")
    status = decisions(lower, upper)
    out = []
    for j, (name, thickness) in enumerate(method.CASES):
        q_lo, q_hi = baseline[j]
        d_lo, d_hi = lower[j]-q_hi, upper[j]-q_lo
        action = "positive" if d_lo > 0. else "negative" if d_hi < 0. else "unresolved"
        out.append(dict(quantity=name, thickness_cm=thickness, estimate=bounds.mean[j],
                        mean_ratio=rate, dispersion=bounds.dispersion[j], cdf_allowance=shift,
                        lower=bounds.lower[j], upper=bounds.upper[j], width=bounds.upper[j]-bounds.lower[j],
                        p_low=lower[j], p_high=upper[j], q_low=q_lo, q_high=q_hi,
                        difference_low=d_lo, difference_high=d_hi, sign=action))
    return dict(comparisons=out, decisions=status, planning=list(planning())), bounds.max_error


def load(root):
    from . import calibration_kostenki_unscreened_archive as archive
    record = json.loads((root/INPUTS[0]).read_text())
    require(record["status"] == "complete" and "failure" not in record
            and record["study"] == archive.protocol(), "Incomplete or changed unscreened calculation")
    require(record["files"] == {p: digest(root/p) for p in INPUTS[1:]}, "Changed simulation evidence")
    archive.check_record(record)
    with (root/INPUTS[1]).open(encoding="utf-8", newline="") as stream:
        groups = list(csv.DictReader(stream))
    archive.check_groups(groups, record["simulation"])
    with np.load(root/INPUTS[2], allow_pickle=False) as file:
        parts = dict(file)
    archive.check_parts(parts, record["simulation"])
    return parts


def report(out, bundle=None):
    root = out if bundle is None else bundle
    try:
        data, error = compare(load(root), reference())
        if bundle is not None:
            out.mkdir(parents=True, exist_ok=False)
            for filename in INPUTS:
                copyfile(bundle/filename, out/filename)
        for name, values in data.items():
            path = out/(name+".csv")
            body = original.encode(values)
            if bundle is not None:
                path.write_bytes(body)
            require(path.read_bytes() == body, f"Changed {name}")
        files = [*INPUTS, *(name+".csv" for name in data)]
        receipt = dict(implementation=digest(Path(__file__)), files={f: digest(out/f) for f in files},
                       counts={name: len(data[name]) for name in data}, penalty=method.LOSS,
                       slopes=list(method.SLOPES), max_inversion_error=error)
        path = out/"receipt.json"
        if bundle is not None:
            write_json(path, receipt)
        require(json.loads(path.read_text()) == receipt, "Changed receipt")
        return data
    except Exception as exc:
        if bundle is not None:
            write_json(bundle/"comparison-failure.json",
                       dict(status="unresolved", comparisons=[[0., 1.]]*4, failure=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bundle", type=Path)
    mode.add_argument("--verify", action="store_true")
    options = parser.parse_args()
    result = report(options.output, options.bundle)
    print("Verified", {k: len(v) for k, v in result.items()})
    for row in result["decisions"]:
        print(row)
