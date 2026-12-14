"""Offline archive and replay of the 80 registered complete-ring designs."""

import argparse
import csv
from fractions import Fraction as Q
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .calibration_minimax import audit, check, coefficients, nested, order, roster, statistic


SOURCE = Path(__file__).resolve()
ROOT = SOURCE.parents[2]
STUDY = ROOT/"comparisons/wrapped-angular-covariance/calibration/identifiability/mixtures"
REGISTERED = "a22e1d590feeca06b95e121b51d87a820d67a665"
EXPECTED = "bc927cdc69bf0cb87258453fe49b72ed844198e2040759105ddd963f52447b0c"
ARCHIVE = "certificates.zip"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def package(work, target):
    expected = {key+".json" for key in roster()}
    check({p.name for p in work.glob("*.json")} == expected, "Wrong design files")
    with ZipFile(target, "w") as handle:
        for name in sorted(expected):
            info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            handle.writestr(info, (work/name).read_bytes())


def check_source(identity):
    files = ("calibration_minimax.py", "calibration_minimax_solver.py", "calibration_tangent.py")
    check(identity["registered"] == REGISTERED and identity["protocol"] == EXPECTED
          and digest(STUDY/"MINIMAX.md") == EXPECTED, "Wrong registered minimax design")
    check(identity["source"] == {name: digest(SOURCE.with_name(name)) for name in files},
          "Wrong source revisions")
    effort = identity["settings"]
    check(effort["initial_intervals"] >= 128 and effort["rounds"] <= 40, "Wrong search budget")


def one_case(archive, key, survey):
    record = json.loads(archive.read(key+".json"))
    check_source(record["identity"])
    result = audit(survey, record)
    check(result == record["checks"], "Changed minimax check")
    steps = record["history"]
    check(len(steps) <= record["identity"]["settings"]["rounds"], "LP budget exceeded")
    summary = dict(key=key, layout=survey.layout, rings=len(survey.radii),
                   longest_km=survey.longest or "unlimited", relative=str(survey.relative),
                   absolute_cm=str(survey.absolute), minimum_km3=str(survey.minimum),
                   logged_solves=len(steps), logged_failures=sum(step["status"] != 0 for step in steps),
                   cpu_seconds=record["cpu_seconds"], search_error=record.get("search_error", ""),
                   example_error=record.get("example_error", ""))
    summary.update({k: v for k, v in result.items() if k != "proofs"})
    for name in ("majorant", "minorant"):
        details = result.get("proofs", {}).get(name, {})
        summary.update({name+"_"+k: v for k, v in details.items()})
    estimates = []
    if "ratio_upper" in result:
        proposal = record["estimator"]
        x, z, t = coefficients(survey, proposal)
        weights = [(1+survey.relative)*(a-b) for a, b in zip(x, z, strict=True)]
        constant = survey.absolute*sum(a+survey.rho*b for a, b in zip(x, z, strict=True))
        ratio = t+survey.offset*sum(x+z)
        examples = record["examples"] if "ratio_lower" in result else None
        y = [Q(r) for r in examples["reports"]] if examples else None
        if examples:
            check(statistic(survey, proposal, y) ==
                  constant+sum(b*u for b, u in zip(weights, y, strict=True)),
                  "Failed to reproduce estimator")
        for i, radius in enumerate(survey.radii):
            estimates.append(dict(key=key, radius_km=radius, multiplier=str(weights[i]),
                                  common_intercept_km3=str(constant), ratio_bound=str(ratio),
                                  example_report_cm=str(y[i]) if examples else ""))
    return record["identity"], summary, estimates


def nesting(cases, results):
    for first, info in cases.items():
        for second, other in cases.items():
            if first == second or not nested(info, other):
                continue
            yield dict(stronger=first, weaker=second, difference=order(results[first], results[second]))


def eight(cases, results):
    """All three equal-count contrasts at common support, reporting errors and minimum."""
    for (a, s), (b, t) in combinations(cases.items(), 2):
        if (len(s.radii) != 8 or len(t.radii) != 8 or s.longest != t.longest
                or s.relative != t.relative or s.absolute != t.absolute or s.minimum != t.minimum):
            continue
        left, right = results[a], results[b]
        if not left["target"] or not right["target"]:
            best = "unresolved"
        elif Q(left["ratio_upper"]) < Q(right["ratio_lower"]):
            best = s.layout
        elif Q(right["ratio_upper"]) < Q(left["ratio_lower"]):
            best = t.layout
        else:
            best = "overlap"
        yield dict(first=a, second=b, smaller_worst_ratio=best)


def table(rows):
    stream = StringIO(newline="")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def replay(path, case=None):
    inputs = roster()
    signature = None
    results, estimates = {}, []
    with ZipFile(path) as archive:
        check(sorted(archive.namelist()) == sorted(k+".json" for k in inputs), "Wrong archive roster")
        for key, survey in inputs.items():
            if case and key != case:
                continue
            meta, item, terms = one_case(archive, key, survey)
            if signature is None:
                signature = meta
            check(meta == signature, "Different study conditions")
            results[key] = item
            estimates.extend(terms)
    if case:
        return dict(conditions=[results[case]], estimators=estimates), signature
    comparisons = list(nesting(inputs, results))
    contrasts = list(eight(inputs, results))
    check(len(contrasts) == 48, "Incomplete layout comparisons")
    return dict(conditions=list(results.values()), estimators=estimates,
                nested=comparisons, eight=contrasts), signature


def report(output, work=None, case=None):
    path = output/ARCHIVE
    if work is not None:
        check(not case, "The full inventory is required to release the archive")
        output.mkdir(parents=True, exist_ok=True)
        package(work, path)
    tables, meta = replay(path, case)
    if case:
        print(json.dumps(tables["conditions"][0], sort_keys=True))
        return
    files = {ARCHIVE: digest(path)}
    for name, values in tables.items():
        target = output/(name+".csv")
        data = table(values)
        if work is not None:
            target.write_bytes(data)
        check(target.read_bytes() == data, f"Different {name} table")
        files[target.name] = digest(target)
    rows = tables["conditions"]
    missed = [r["key"] for r in rows if not r["target"]]
    receipt = dict(inputs=meta, replay=digest(SOURCE), files=files, missed=missed,
                   records={k: len(v) for k, v in tables.items()})
    marker = output/"receipt.json"
    if work is not None:
        marker.write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n")
    check(json.loads(marker.read_text()) == receipt, "Different minimax archive")
    print("Replayed", len(rows), "designs and", len(tables["nested"]),
          "nesting comparisons with", len(missed), "unresolved precision targets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY/"minimax")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bundle", type=Path)
    action.add_argument("--verify", action="store_true")
    action.add_argument("--case", choices=roster())
    args = parser.parse_args()
    report(args.output, args.bundle, args.case)
