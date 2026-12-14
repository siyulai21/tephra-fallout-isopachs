"""Reproduce the point-reading design study. Arithmetic verification needs only Python."""

import argparse
from csv import DictReader
from fractions import Fraction as Q
import json
from itertools import combinations
from pathlib import Path
from time import process_time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import calibration_bearings as math
from .calibration_minimax import order
from .calibration_minimax_report import REGISTERED as PRIOR, STUDY, digest, table
from .calibration_ring_checks import history
from .calibration_tangent import check


REGISTERED = "d7681b9e525fdb0b21875f5d29ad1aa64e907f98"
PLAN = "c7a4a988f164e1d188f9e7e1a865f3bef0900e3a9a1de141856b4618758e8bb8"
ARCHIVE = "certificates.zip"


def signature():
    check(digest(STUDY/"BEARINGS.md") == PLAN, "Changed angular sampling design")
    stems = ["tangent", "minimax", "minimax_solver", "minimax_report", "ring_search",
             "ring_checks", "bearings", "bearings_driver"]
    paths = [Path(__file__).with_name("calibration_"+key+".py") for key in stems]
    return dict(plan=PLAN, registered=REGISTERED, scripts={p.name: digest(p) for p in paths})


def generate(work, case=None):
    from .calibration_ring_search import original, search

    identity = dict(**signature(), parent=original.identity())
    work.mkdir(parents=True, exist_ok=True)
    for index, (name, design) in enumerate(math.roster().items(), 1):
        if case and name != case:
            continue
        path = work/(name+".json")
        if path.exists():
            row = json.loads(path.read_text())
            check(row["source"] == identity and row["checks"] == math.audit(design, row),
                  "Wrong saved calculation")
            history(design.relaxed(), row)
            continue
        before = process_time()
        row = search(design.relaxed())
        row.update(source=identity, design=design.definition())
        if "examples" in row:
            # The underlying LP uses transformed errors. Those reports are
            # fictitious and must not stand in for the physical point data.
            candidate = row.pop("examples")
            try:
                row["examples"] = math.construct(design, candidate)
            except (ArithmeticError, ValueError) as error:
                row.update(example_error=str(error), rejected_atoms=candidate)
        row["checks"] = math.audit(design, row)
        row["adverse"] = history(design.relaxed(), row)
        row["cpu_seconds"] = round(process_time()-before, 6)
        check(signature() == {k: v for k, v in identity.items() if k != "parent"},
              "Changed source during point design")
        tmp = path.with_suffix(".pending")
        tmp.write_text(json.dumps(row, indent=2, sort_keys=True, allow_nan=False)+"\n")
        tmp.replace(path)
        print(f"{index}/48", name, "target", row["checks"]["target"],
              "CPU seconds", row["cpu_seconds"], flush=True)


def compare(first, second):
    if not first["target"] or not second["target"]:
        return "unresolved"
    if Q(first["ratio_upper"]) < Q(second["ratio_lower"]):
        return "first"
    if Q(second["ratio_upper"]) < Q(first["ratio_lower"]):
        return "second"
    return "overlap"


def contrasts(results):
    designs = math.roster()
    nested, paired = [], []
    for (name, a), (other, b) in combinations(designs.items(), 2):
        left, right = results[name], results[other]
        for key1, key2, d1, d2 in ((name, other, a, b), (other, name, b, a)):
            if math.nested(d1, d2):
                nested.append(dict(stronger=key1, weaker=key2, difference=order(results[key1], results[key2])))
        if (a.slope == b.slope and a.survey.longest == b.survey.longest
                and a.survey.absolute == b.survey.absolute):
            paired.append(dict(first=name, second=other, smaller=compare(left, right)))
    check(len(nested) == 249 and len(paired) == 48, "Incomplete angular comparisons")
    return nested, paired


def controls(results, parent):
    receipt = json.loads((parent/"receipt.json").read_text())
    original = parent/"conditions.csv"
    check(receipt["inputs"]["registered"] == PRIOR
          and receipt["files"][original.name] == digest(original), "Changed prior comparison")
    with original.open() as handle:
        items = {r["key"]: r for r in DictReader(handle)}
    rows = []
    for name, design in math.roster().items():
        if design.slope or len(design.survey.radii) != 12:
            continue
        key = name.replace("n12-k0-", "twelve-").replace("-a", "-e0.05-a")
        earlier = items[key]
        check(earlier["target"] in ("True", "False"), "Missing earlier decision")
        status = "unresolved"
        if earlier["target"] == "True" and results[name]["target"]:
            check(compare(earlier, results[name]) == "overlap", "Disjoint zero-slope brackets")
            status = "overlap"
        rows.append(dict(key=name, primary=key, result=status))
    check(len(rows) == 4 and len(items) == 80, "Missing zero-slope controls")
    return rows, digest(original)


def one(name, design, item):
    result = math.audit(design, item)
    faults = history(design.relaxed(), item)
    check(result == item["checks"] and item["adverse"] == faults, "Changed point-reading audit")
    survey = design.survey
    row = dict(key=name, rings=len(survey.radii), sites_per_ring=design.sites_per_circle,
               K=design.slope, longest_km=survey.longest, absolute_cm=str(survey.absolute),
               relative=str(survey.relative), cpu_seconds=item["cpu_seconds"], stop=item["stop"],
               logged_solves=len(item["history"]), rejected_majorants=len(faults),
               search_error=item.get("search_error", ""), example_error=item.get("example_error", ""))
    row.update({k: v for k, v in result.items() if k != "proofs"})
    for key, outcome in result.get("proofs", {}).items():
        row.update({key+"_"+k: v for k, v in outcome.items()})
    terms = []
    if "ratio_upper" in result:
        weights, offset, ratio = math.rule(design, item["estimator"])
        for j, (r, w) in enumerate(zip(survey.radii, weights, strict=True)):
            terms.append(dict(key=name, radius_km=r, mean_weight=str(w),
                              common_intercept_km3=str(offset), ratio_bound=str(ratio),
                              example_report_cm=(item["examples"]["reports"][j]
                                                 if "ratio_lower" in result else "")))
    return row, terms


def package(work, path):
    expected = {key+".json" for key in math.roster()}
    check({p.name for p in work.glob("*.json")} == expected, "Incomplete point roster")
    with ZipFile(path, "w") as archive:
        for name in sorted(expected):
            member = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, (work/name).read_bytes())


def report(output, parent, work=None, case=None):
    release = output/ARCHIVE
    if work:
        check(not case, "Complete results required for publication")
        output.mkdir(parents=True, exist_ok=True)
        package(work, release)
    inputs = math.roster()
    current = signature()
    collected = None
    results, rules = {}, []
    with ZipFile(release) as archive:
        check(sorted(archive.namelist()) == sorted(n+".json" for n in inputs), "Changed inventory")
        for name, design in inputs.items():
            if case and case != name:
                continue
            row = json.loads(archive.read(name+".json"))
            source = row["source"]
            check({k: v for k, v in source.items() if k != "parent"} == current
                  and source["parent"]["registered"] == PRIOR, "Wrong angular source")
            if collected is None:
                collected = source
            check(source == collected, "Different source across conditions")
            results[name], terms = one(name, design, row)
            rules.extend(terms)
    if case:
        print(json.dumps(results[case], sort_keys=True))
        return
    nested, pairs = contrasts(results)
    previous, reference = controls(results, parent)
    tables = dict(conditions=list(results.values()), estimators=rules, nested=nested,
                  comparisons=pairs, isotropic=previous)
    files = {ARCHIVE: digest(release)}
    for label, data in tables.items():
        target = output/(label+".csv")
        content = table(data)
        if work:
            target.write_bytes(content)
        check(target.read_bytes() == content, "Changed angle comparison")
        files[target.name] = digest(target)
    missed = [n for n, row in results.items() if not row["target"]]
    receipt = dict(identity=collected, complete_ring_csv=reference, files=files, missed=missed,
                   sizes={k: len(v) for k, v in tables.items()})
    path = output/"receipt.json"
    if work:
        path.write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n")
    check(json.loads(path.read_text()) == receipt, "Changed bearing-study receipt")
    print("Checked", len(results), "layouts,", len(nested), "nested cases and", len(pairs),
          "paired comparisons with", len(missed), "unresolved targets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY/"bearings")
    parser.add_argument("--parent", type=Path, default=STUDY/"minimax")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--work", type=Path)
    action.add_argument("--bundle", type=Path)
    action.add_argument("--verify", action="store_true")
    parser.add_argument("--case", choices=math.roster())
    args = parser.parse_args()
    if args.work:
        generate(args.work, args.case)
    else:
        report(args.output, args.parent, args.bundle, args.case)
