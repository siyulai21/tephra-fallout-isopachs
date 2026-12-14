"""Supplemental recovery and arithmetic checks for interrupted complete-ring LPs.

The initial 80-record archive remains a fixed input. The verification path
uses only the standard library. All solver diagnostics concern proposals.
"""

import argparse
from csv import DictReader
import json
from pathlib import Path
from time import process_time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import calibration_minimax_report as primary
from .calibration_minimax import audit, roster
from .calibration_ring_checks import history
from .calibration_tangent import check, damp, read_number, volume

PARENT = primary.STUDY/"minimax"
REGISTERED = "92e73876f5718b8da225de02362c40ba0d29eab0"
PLAN = "2395cdc92b59d248ba66724671b1f53c661d52c1c1ae02df37c16d9faa704855"
FIXED = {
    "certificates.zip": "1151351c6569109e76348bf5b0bdca27bf6c5f234647dc4cc08536f2f3dcc5e7",
    "conditions.csv": "ece8d42b0a3c81592d24183d3eb372038aef4afd3006865d4be5779c22da5e7a",
    "receipt.json": "df02cf941f3ca004aba71698dbe35e246163a3d2eb3c59d3d0f6d654f6eda3bb"
}


def parent_records():
    check(FIXED and all(primary.digest(PARENT/file) == tag for file, tag in FIXED.items()),
          "Changed original minimax evidence")
    receipt = json.loads((PARENT/"receipt.json").read_text())
    primary.check_source(receipt["inputs"])
    check(receipt["replay"] == primary.digest(primary.SOURCE), "Changed primary verifier")
    with (PARENT/"conditions.csv").open() as handle:
        entries = list(DictReader(handle))
    cases = roster()
    check([e["key"] for e in entries] == list(cases), "Wrong complete-ring roster")
    reference = {}
    for e in entries:
        check(e["target"] in ("False", "True"), "Invalid primary outcome")
        reference[e["key"]] = {k: v for k, v in e.items() if v}
        reference[e["key"]]["target"] = e["target"] == "True"
    selected = {}
    with ZipFile(PARENT/primary.ARCHIVE) as archive:
        for key, survey in cases.items():
            row = json.loads(archive.read(key+".json"))
            check(row["survey"] == survey.definition() and row["identity"] == receipt["inputs"],
                  "Changed primary solver or case")
            if row.get("search_error") == "Nonpositive proposal" and "estimator" not in row:
                check(not reference[key]["target"] and "ratio_upper" not in reference[key],
                      "Original failure carried a verified estimator")
                selected[key] = row
    check(selected, "No interrupted search found")
    return reference, selected, receipt["inputs"]


def signature():
    check(primary.digest(PARENT/"REFINE.md") == PLAN, "Changed follow-up design")
    stems = ("tangent", "minimax", "minimax_solver", "minimax_report",
             "ring_search", "ring_checks", "minimax_refine")
    paths = [Path(__file__).with_name("calibration_"+k+".py") for k in stems]
    return dict(plan=PLAN, registered=REGISTERED, fixed=FIXED,
                sources={p.name: primary.digest(p) for p in paths})


def sign_bounds(survey, raw, beta):
    """Lower G, upper G and upper H. Bound signed numerators before dividing."""
    check(survey.start <= beta <= survey.end, "Off-support sign test")
    x = tuple(map(read_number, raw["x"]))
    z = tuple(map(read_number, raw["z"]))
    check(len(x) == len(z) == len(survey.radii) and min(x+z) >= 0,
          "Invalid unscaled proposal")
    g_low = g_high = h_high = 0
    for radius, a, b in zip(survey.radii, x, z, strict=True):
        low, high = damp(radius*beta)
        g = a-survey.rho*b
        h = survey.rho*a-b
        g_low += g*(low if g >= 0 else high)
        g_high += g*(high if g >= 0 else low)
        h_high += h*(high if h >= 0 else low)
    lo, hi = volume(beta)[0]
    check(0 < lo <= hi, "Unresolved positive mass")
    return (g_low/(hi if g_low >= 0 else lo), g_high/(lo if g_high >= 0 else hi),
            h_high/(lo if h_high >= 0 else hi))


def grid_test(survey, event):
    """Can the proposal pass on the exact grid, yet fail between nodes at every scale?"""
    adverse = read_number(event["adverse"])
    grid = list(map(read_number, event["rates"]))
    check(grid == sorted(set(grid)) and grid[0] == survey.start and grid[-1] == survey.end,
          "Unexpected diagnostic grid")
    raw = event["raw"]
    _, point_upper, _ = sign_bounds(survey, raw, adverse)
    values = [sign_bounds(survey, raw, beta) for beta in grid]
    g = min(v[0] for v in values)
    h = max(v[2] for v in values)
    off_grid = adverse not in grid
    result = dict(grid_count=len(grid), grid_g_lower=str(g), grid_h_upper=str(h),
                  point_g_upper=str(point_upper), off_grid=off_grid,
                  grid_pass_only=bool(off_grid and g > 0 and point_upper < 0))
    if g > 0:
        result.update(grid_scale=str(1/g), grid_ceiling=str(max(survey.rho, h/g)))
    return result


def reproduce(survey):
    """Rerun the unmodified generator through its original first failure."""
    from .calibration_minimax_solver import propositions

    prefix = dict(history=[])
    try:
        for log, _ in propositions(survey):
            prefix["history"].append(log)
    except (ValueError, RuntimeError, ArithmeticError) as error:
        prefix["search_error"] = str(error)
    return prefix


def diagnostics(survey, prior, record):
    flags = history(survey, record)
    for fault in flags:
        event = record["history"][fault["round"]-1]
        value, _, rate = min((float(v), read_number(r), r) for v, r in event["minima_g"])
        check(rate == event["adverse"] and value == event["min_g"], "Wrong recorded extremum")
        fault.update(grid_test(survey, event))
    prefix = {k: prior[k] for k in ("history", "search_error")}
    steps = record["history"]
    match = (prefix == record["prefix"] and not prefix["history"] and bool(steps)
             and steps[0].get("rejected") == "nonpositive")
    return dict(reproduced=match, faults=flags)


def generate(work):
    from .calibration_ring_search import original, search

    _, selected, identity = parent_records()
    source = signature()
    check(original.identity() == identity, "Different original solver environment")
    work.mkdir(parents=True, exist_ok=True)
    for key, prior in selected.items():
        survey, path = roster()[key], work/(key+".json")
        if path.exists():
            row = json.loads(path.read_text())
            check(row["identity"] == identity and row["source"] == source and
                  audit(survey, row) == row["checks"] and
                  diagnostics(survey, prior, row) == row["diagnostics"], "Changed stored calculation")
            continue
        before = process_time()
        prefix = reproduce(survey)
        row = search(survey)
        row.update(prefix=prefix, identity=identity, source=source, survey=survey.definition())
        row["diagnostics"] = diagnostics(survey, prior, row)
        row["checks"] = audit(survey, row)
        row["cpu_seconds"] = round(process_time()-before, 6)
        check(source == signature(), "Changed search code")
        tmp = path.with_suffix(".pending")
        tmp.write_text(json.dumps(row, indent=2, sort_keys=True, allow_nan=False)+"\n")
        tmp.replace(path)
        print(key, "reproduced", row["diagnostics"]["reproduced"], "target",
              row["checks"]["target"], "CPU s", row["cpu_seconds"], flush=True)


def package(work, archive, selected):
    expected = {key+".json" for key in selected}
    check({p.name for p in work.glob("*.json")} == expected, "Incomplete eligible subset")
    with ZipFile(archive, "w") as bundle:
        for name in sorted(expected):
            item = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            item.compress_type = ZIP_DEFLATED
            item.external_attr = 0o100644 << 16
            bundle.writestr(item, (work/name).read_bytes())


def report(output, work=None):
    reference, selected, identity = parent_records()
    source = signature()
    target = output/primary.ARCHIVE
    check(output.resolve() != PARENT.resolve(), "Keep primary evidence separate")
    if work:
        output.mkdir(parents=True, exist_ok=True)
        package(work, target, selected)
    all_cases = roster()
    updated = dict(reference)
    cases, estimates, adverse = [], [], []
    with ZipFile(target) as archive:
        check(sorted(archive.namelist()) == sorted(k+".json" for k in selected),
              "Changed supplemental roster")
        for key, prior in selected.items():
            survey = all_cases[key]
            row = json.loads(archive.read(key+".json"))
            check(row["identity"] == identity and row["source"] == source, "Changed source")
            _, info, terms = primary.one_case(archive, key, survey)
            observations = diagnostics(survey, prior, row)
            check(observations == row["diagnostics"], "Changed numerical diagnosis")
            info.update(primary_error=prior["search_error"], reproduced=observations["reproduced"],
                        stop=row["stop"], adverse_count=len(observations["faults"]))
            for fault in observations["faults"]:
                adverse.append(dict(key=key, **fault))
            cases.append(info)
            estimates.extend(terms)
            updated[key] = info
    nested = list(primary.nesting(all_cases, updated))
    for pair in nested:
        pair["uses_supplement"] = pair["stronger"] in selected or pair["weaker"] in selected
    tables = dict(conditions=cases, estimators=estimates, adverse=adverse, nested=nested)
    files = {target.name: primary.digest(target)}
    for name, rows in tables.items():
        path = output/(name+".csv")
        raw = primary.table(rows)
        if work:
            path.write_bytes(raw)
        check(path.read_bytes() == raw, "Changed supplemental table")
        files[path.name] = primary.digest(path)
    receipt = dict(source=source, files=files, records={k: len(v) for k, v in tables.items()},
                   original_missed=[k for k, v in reference.items() if not v["target"]],
                   supplemented_missed=[k for k, v in updated.items() if not v["target"]])
    marker = output/"receipt.json"
    if work:
        marker.write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n")
    check(json.loads(marker.read_text()) == receipt, "Changed supplemental receipt")
    print("Replayed", len(cases), "supplements,", len(adverse), "adverse points and",
          len(nested), "nesting implications")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PARENT/"refined")
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--work", type=Path)
    task.add_argument("--bundle", type=Path)
    task.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.work:
        generate(args.work)
    else:
        report(args.output, args.bundle)
