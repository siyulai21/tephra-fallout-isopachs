"""Search, verify and compare twenty matched log-slope and mixture designs."""

import argparse
from csv import DictReader
from decimal import __libmpdec_version__
from fractions import Fraction as Q
import json
from pathlib import Path
import platform
from time import process_time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import calibration_minimax_report as primary
from .calibration_minimax import enclosing, order, roster
from .calibration_slope_search import DIVISOR, PRECISION, ROUNDS, search
from .calibration_slopes import BITS, Problem, verify
from .calibration_tangent import check, read_number


ROOT = primary.STUDY
PARENT = ROOT/"minimax"
REGISTERED = "019ba5031b356db98009b735dca4d3adcf1bce76"
PLAN = "3cf9aa5879b9b4cabbabf0115db9cd379084d22f23cf2bd171bc1d1e6633b221"
FIXED = {
    "certificates.zip": "1151351c6569109e76348bf5b0bdca27bf6c5f234647dc4cc08536f2f3dcc5e7",
    "conditions.csv": "ece8d42b0a3c81592d24183d3eb372038aef4afd3006865d4be5779c22da5e7a",
    "receipt.json": "df02cf941f3ca004aba71698dbe35e246163a3d2eb3c59d3d0f6d654f6eda3bb"
}
ARCHIVE = "partitions.zip"


def designs():
    return {key: s for key, s in roster().items() if s.relative == Q(1, 20) and not s.absolute}


def signature():
    check(primary.digest(ROOT/"SLOPES.md") == PLAN, "Changed slope protocol")
    check(all(primary.digest(PARENT/name) == tag for name, tag in FIXED.items()),
          "Changed comparison study")
    stems = ("tangent", "minimax", "minimax_report", "slopes", "slope_search", "slope_report")
    paths = [Path(__file__).with_name("calibration_"+k+".py") for k in stems]
    return dict(registered=REGISTERED, plan=PLAN, parent=FIXED,
                files={p.name: primary.digest(p) for p in paths},
                settings=dict(precision=PRECISION, bisections=ROUNDS, dyadic_bits=BITS))


def prior():
    with (PARENT/"conditions.csv").open() as stream:
        rows = {item["key"]: item for item in DictReader(stream)}
    check(list(rows) == list(roster()), "Changed primary roster")
    selected = {k: rows[k] for k in designs()}
    check(len(selected) == 20 and all(r["target"] == "True" for r in selected.values()),
          "Missing parent bracket")
    return selected


def replay(survey, record):
    """Validate the trace and independently derive the two bounds from the final switches."""
    check(record["survey"] == survey.definition(), "Different ring definition")
    model = Problem.from_survey(survey)
    steps = record["history"]
    check(len(steps) <= ROUNDS+2, "Excess proposal rounds")
    for step in steps:
        check(read_number(step["trial"]) > 0, "Negative proposed ratio")
        read_number(step["objective"])
        for h, text in zip(model.gaps, step["switches"], strict=True):
            unit = read_number(text)*DIVISOR/h
            check(0 <= unit <= DIVISOR and unit.denominator == 1, "Off-grid switch")
    if len(steps) != ROUNDS+2:
        check(record.get("search_error") and "checks" not in record, "Missing proposed partition")
        return dict(summary=dict(target=False), weights=[], trials=[])
    try:
        result = verify(model, steps[-1]["switches"])
    except ArithmeticError as error:
        check(str(error) == record.get("verification_error") and "checks" not in record,
              "Changed failed inequality check")
        return dict(summary=dict(target=False), weights=[], trials=[])
    check(record["checks"] == result and "verification_error" not in record
          and "search_error" not in record, "Altered slope certificate")
    return result


def generate(work, name=None):
    source = signature()
    prior()
    runtime = dict(python=platform.python_version(), decimal=__libmpdec_version__)
    work.mkdir(parents=True, exist_ok=True)
    for index, (key, survey) in enumerate(designs().items(), 1):
        if name and name != key:
            continue
        path = work/(key+".json")
        if path.exists():
            saved = json.loads(path.read_text())
            check(saved["source"] == source and saved["environment"] == runtime, "Different saved run")
            replay(survey, saved)
            continue
        start = process_time()
        model = Problem.from_survey(survey)
        record = dict(source=source, environment=runtime, survey=survey.definition(), history=[])
        try:
            search(model, trace=record["history"])
        except (ArithmeticError, ValueError) as error:
            record.update(search_error=str(error))
        else:
            try:
                record["checks"] = verify(model, record["history"][-1]["switches"])
            except ArithmeticError as error:
                record.update(verification_error=str(error))
        result = replay(survey, record)
        record["cpu_seconds"] = round(process_time()-start, 6)
        check(signature() == source, "Changing code during slope study")
        tmp = path.with_suffix(".pending")
        tmp.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False)+"\n")
        tmp.replace(path)
        print(f"{index}/20", key, "target", result["summary"]["target"],
              "CPU seconds", record["cpu_seconds"], flush=True)


def compare(key, mixture, slope):
    """The earlier class is contained in the present one."""
    outcome = order(mixture, slope)
    result = dict(key=key, comparison=outcome, mixture_factor_lower=mixture["factor_lower"],
                  mixture_factor_upper=mixture["factor_upper"])
    if slope["target"]:
        a, b = read_number(slope["factor_lower"]), read_number(slope["factor_upper"])
        lo = max(Q(1), a/read_number(mixture["factor_upper"]))
        hi = b/read_number(mixture["factor_lower"])
        check(lo <= hi, "Different class ordering in factor units")
        result.update(slope_factor_lower=slope["factor_lower"], slope_factor_upper=slope["factor_upper"],
                      change_lower=enclosing(lo), change_upper=enclosing(hi, upward=True))
    else:
        result["comparison"] = "unresolved"
    return result


def package(work, target):
    expected = {k+".json" for k in designs()}
    check({p.name for p in work.glob("*.json")} == expected, "Missing slope cases")
    with ZipFile(target, "w") as archive:
        for key in sorted(expected):
            member = ZipInfo(key, (1980, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, (work/key).read_bytes())


def report(output, work=None):
    source = signature()
    cases, parent = designs(), prior()
    archive = output/ARCHIVE
    check(PARENT.resolve() != output.resolve(), "Use a separate output for slope results")
    if work:
        output.mkdir(parents=True, exist_ok=True)
        package(work, archive)
    results = {}
    estimates, trials, comparisons = [], [], []
    environment = None
    with ZipFile(archive) as data:
        check(sorted(data.namelist()) == sorted(k+".json" for k in cases), "Changed slope roster")
        for name, survey in cases.items():
            candidate = json.loads(data.read(name+".json"))
            if environment is None:
                environment = candidate["environment"]
            check(candidate["source"] == source and environment == candidate["environment"],
                  "Mixed source or environment")
            checks = replay(survey, candidate)
            details = dict(key=name, layout=survey.layout, count=len(survey.radii),
                           longest_km=survey.longest or "unlimited", cpu_seconds=candidate["cpu_seconds"],
                           search_error=candidate.get("search_error", ""),
                           verification_error=candidate.get("verification_error", ""))
            result = results[name] = dict(**details, **checks["summary"])
            estimates.extend(dict(key=name, **row) for row in checks["weights"])
            trials.extend(dict(key=name, **row) for row in checks["trials"])
            comparisons.append(compare(name, parent[name], result))
    nested = list(primary.nesting(cases, results))
    paired = list(primary.eight(cases, results))
    check(len(nested) == 80 and len(paired) == 12, "Incomplete design contrasts")
    tables = dict(conditions=list(results.values()), coefficients=estimates, residuals=trials,
                  classes=comparisons, nested=nested, eight=paired)
    fixed = {ARCHIVE: primary.digest(archive)}
    for name, rows in tables.items():
        target = output/(name+".csv")
        raw = primary.table(rows)
        if work:
            target.write_bytes(raw)
        check(target.read_bytes() == raw, "Changed slope table")
        fixed[target.name] = primary.digest(target)
    missed = [name for name, entry in results.items() if not entry["target"]]
    receipt = dict(source=source, files=fixed, environment=environment, missed=missed,
                   sizes={k: len(v) for k, v in tables.items()})
    marker = output/"receipt.json"
    if work:
        marker.write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n")
    check(json.loads(marker.read_text()) == receipt, "Changed slope comparison")
    print("Replayed 20 cases, 80 nesting comparisons and 12 equal-count contrasts,",
          len(missed), "unresolved targets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"slopes")
    parser.add_argument("--case", choices=designs())
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--work", type=Path)
    task.add_argument("--bundle", type=Path)
    task.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.work:
        generate(args.work, args.case)
    elif args.case:
        parser.error("--case requires --work")
    else:
        report(args.output, args.bundle)
