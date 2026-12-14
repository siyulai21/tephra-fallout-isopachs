"""Recheck the published continuous-thinning extrema using only the standard library."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import process_time
from zipfile import ZipFile

from . import calibration_tangent as math
from .calibration_tangent import Q, check, read_number


SOURCE = Path(__file__).resolve().parents[2]/"comparisons/wrapped-angular-covariance/calibration/identifiability/mixtures"
INPUT = {
    "TANGENTS.md": "4214ed1bfe7af73cc42885dac860bdcfe433a4c6ab2b1164b3e8182f4a9cae35",
    "PLAN.md": "6dd5359b48c68879236f2d6abff609bb6ba801c01e88c4d99bb6e8565ac8204d",
    "certificates.zip": "1b1c70a0dd8a9441022ff6598ba110a1b427fcf19df644796781d8b3f95df72c",
    "rings.csv": "54e36716a46b7dcaaebb8cd017c964ad49c9bb5f2cd47916479b0ad8738f2007",
    "conditions.csv": "5708245c74a5d1a6bf566e8f7f1b6f7427e1f7850dbdfe5fbcf18ca727c06a00",
}
TRUTHS = {"single": 24, "fork": 45, "secondary": 21, "diffuse": 50}
SEEDS = (72437, 191411, 333667)
TOLERANCE = ("0.005", "0.05", "0.20")
LENGTHS = (300, 3000, 10000, 0)
ROSTER = tuple("-".join(map(str, t)) for t in product(TRUTHS, SEEDS, (6, 8), TOLERANCE, LENGTHS))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def identity():
    check({name: digest(SOURCE/name) for name in INPUT} == INPUT, "Changed alternate audit input")
    files = [Path(__file__), Path(math.__file__)]
    return dict(inputs=INPUT, sources={p.name: digest(p) for p in files}, grid_denominator=math.UNIT)


def canonical(data):
    return (json.dumps(data, allow_nan=False, sort_keys=True, indent=2)+"\n").encode()


def table(rows):
    result = StringIO()
    names = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(result, fieldnames=names, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return result.getvalue().encode()


def pairs():
    with (SOURCE/"rings.csv").open() as source:
        rows = list(csv.DictReader(source))
    index = {(row["shape"], int(row["seed"]), int(row["ring"])): row for row in rows}
    check(len(index) == len(rows) == 96, "Changed ring information")
    with (SOURCE/"conditions.csv").open() as source:
        entries = list(csv.DictReader(source))
    published = {row["key"]: row for row in entries}
    check(len(entries) == len(ROSTER) == 288 and set(published) == set(ROSTER), "Changed comparison roster")
    with ZipFile(SOURCE/"certificates.zip") as archive:
        files = archive.namelist()
        check(len(files) == 289 and set(files) == {"inputs.json", *(k+".json" for k in ROSTER)},
              "Different witness inventory")
        cases = json.loads(archive.read("inputs.json"))["tests"]["cases"]
        original = {(c["shape"], c["seed"]): c for c in cases}
        check(len(cases) == len(original) == 12, "Wrong original inventory")
        for shape, seed in product(TRUTHS, SEEDS):
            item = original[shape, seed]
            for ring in range(8):
                recorded = index[shape, seed, ring+1]
                check(recorded["radius_km"] == item["radii_km"][ring]
                      and recorded["mean_cm"] == item["targets_cm"][ring], "Changed ring values")
        for key in ROSTER:
            actual = published[key]
            case = json.loads(archive.read(key+".json"))
            header = case["header"]
            shape, seed, n, eps, length = key.split("-")
            seed, n, length = int(seed), int(n), int(length)
            check((header["shape"], header["seed"], header["rings"], header["tolerance"], header["longest_km"])
                  == (shape, seed, n, eps, length) and case["key"] == key,
                  "Unmatched stored witness")
            check(all(str(header[k]) == actual[k] for k in header) and read_number(actual["true_km3"]) == TRUTHS[shape],
                  "Changed input metadata or truth")
            rings = [index[shape, seed, ring+1] for ring in range(n)]
            radii = tuple(read_number(r["radius_km"]) for r in rings)
            tolerance = read_number(eps)
            values = [read_number(r["mean_cm"]) for r in rings]
            intervals = tuple(((1-tolerance)*v, (1+tolerance)*v) for v in values)
            start = Q(1, length) if length else Q(0)
            yield key, math.Problem(radii, intervals, start, Q(1, 3)), actual, case["trace"]


def side(data, actual, trace, kind):
    entry = trace["history"][-1]
    check(entry["kind"] == kind and entry["status"] == 0, "Missing final LP proposal")
    objective, slack = math.certificate(data, kind, entry["proposal"]["coefficients"])
    if kind == "exclude":
        check(trace["status"] == "excluded" and objective >= read_number(actual["separating_margin"]) > 0,
              "Unconfirmed positive separating margin")
        primal = "inapplicable"
    else:
        prefix = "min" if kind == "minimum" else "max"
        check(trace["status"] == "complete" and actual[kind] == "True", "Unconfirmed reported extremum")
        reported = read_number(actual[prefix+"_dual"])
        inner = read_number(actual[prefix+"_example"])
        lo, hi = math.feasible(data, entry["atoms"])
        if kind == "minimum":
            check(0 < reported <= objective <= hi <= inner, "Unconfirmed lower or inward minimum")
        else:
            check(inner <= lo <= objective <= reported, "Unconfirmed upper or inward maximum")
        check(abs(inner-reported)*10000 <= max(1, inner), "Unconfirmed numerical precision")
        primal = "verified"
    result = math.prove(data, slack)
    return dict(**result, objective=str(objective), primal=primal)


def ratio_and_total(actual):
    low, left, right, high, published_low, published_high, target = (
        read_number(actual[k]) for k in (
            "min_dual", "min_example", "max_example", "max_dual", "ratio_lower", "ratio_upper", "true_km3"))
    check(0 < low <= left <= right <= high, "Incompatible reported endpoints")
    check(1 <= published_low <= right/left <= high/low <= published_high, "Unconfirmed ratio interval")
    status = ("above" if target > high else "below" if target < low else
              "attainable" if left <= target <= right else "unresolved")
    check(status == actual["true_total"] and status != "unresolved", "Unconfirmed total classification")


def candidate(key, data, actual, runs):
    details = []
    summary = dict(key=key, original=actual["status"], original_total=actual["true_total"])
    try:
        if actual["status"] == "feasible":
            check(len(runs) == 2, "Incomplete feasible pair")
            targets = ("minimum", "maximum")
        else:
            check(actual["status"] == "excluded" and actual["true_total"] == "unavailable",
                  "Unexpected problem status")
            targets = ("exclude",)
            runs = runs[-1:]
        for kind, trial in zip(targets, runs, strict=True):
            try:
                result = side(data, actual, trial, kind)
            except (KeyError, ValueError, ArithmeticError) as exc:
                result = dict(status="uncertain", reason=str(exc))
            details.append(dict(key=key, direction=kind, **result))
        check(all(r["status"] == "verified" for r in details), "Missing independently verified endpoint")
        if actual["status"] == "feasible":
            ratio_and_total(actual)
        summary.update(audit="confirmed")
    except (KeyError, ValueError, ArithmeticError) as exc:
        summary.update(audit="withheld", reason=str(exc))
    return dict(summary=summary, details=details)


def completed(path, signature, job):
    if path.exists():
        item = json.loads(path.read_text())
        raw = canonical(item["record"])
        check(item["signature"] == signature and sha256(raw).hexdigest() == item["sha256"]
              and item["record"]["summary"]["key"] == job[0], "Different resumed checkpoint")
        return item["record"]
    record = candidate(*job)
    item = dict(record=record, signature=signature, sha256=sha256(canonical(record)).hexdigest())
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        out.write(canonical(item))
        temporary = Path(out.name)
    temporary.replace(path)
    # Both fresh and resumed rows use the same column order.
    return json.loads(canonical(record))


def report(output, *, work=None):
    before = process_time()
    signature = identity()
    rows, outcomes = [], []
    if work is not None:
        work.mkdir(parents=True, exist_ok=True)
    for index, job in enumerate(pairs(), 1):
        if work is None:
            row = json.loads(canonical(candidate(*job)))
        else:
            row = completed(work/(job[0]+".json"), signature, job)
        rows.extend(row["details"])
        outcomes.append(row["summary"])
        if not index % 12:
            print(index, "of 288 checked, CPU seconds", round(process_time()-before, 3), flush=True)
    check(identity() == signature, "Sources changed during audit")
    totals = dict(Counter(r["audit"] for r in outcomes))
    evidence = {"claims.csv": table(outcomes), "witnesses.csv": table(rows)}
    receipt = dict(protocol=signature, totals=totals, witnesses=len(rows),
                   digests={k: sha256(v).hexdigest() for k, v in evidence.items()})
    evidence["receipt.json"] = canonical(receipt)
    if work is not None:
        output.mkdir(parents=True, exist_ok=True)
    for key, content in evidence.items():
        path = output/key
        if work is not None:
            path.write_bytes(content)
        check(content == path.read_bytes(), "Independent arithmetic replay differs")
    check(len(outcomes) == 288 and totals == {"confirmed": 288} and len(rows) == 520,
          "Investigate withheld independent confirmations")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=SOURCE/"tangents")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--work", type=Path, help="Checkpoint by condition and write the public ledgers")
    action.add_argument("--verify", action="store_true", help="Recompute every certificate from scratch")
    action.add_argument("--case", choices=ROSTER, metavar="KEY", help="Check one condition without writing")
    args = parser.parse_args()
    if args.case:
        identity()
        record = candidate(*next(job for job in pairs() if job[0] == args.case))
        print(canonical(record).decode().strip())
        check(record["summary"]["audit"] == "confirmed", "Confirmation withheld")
    else:
        report(args.output, work=args.work)
