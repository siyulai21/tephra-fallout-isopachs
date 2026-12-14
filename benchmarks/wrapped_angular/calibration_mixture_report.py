"""Replay all registered continuous-rate bounds and contradictions without optimization."""

import argparse
import csv
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from .calibration_mixture_bounds import require
from .calibration_mixture_checks import classification, nested, trace
from .calibration_mixture_inputs import OUTPUT, controls, roster
from .calibration_mixtures import protocol
from .calibration_runs import digest, write_json


ARCHIVE = "certificates.zip"
TABLES = ("conditions", "groups", "nested", "rings", "pulses")


def pack(work, target):
    inputs = json.loads((work/"inputs.json").read_text())
    names = ["inputs"]+[name for name, *_ in roster(inputs["tests"]["cases"])]
    paths = [work/(name+".json") for name in names]
    require(set(paths) == set(work.glob("*.json")), "Incomplete or unexpected solution files")
    tmp = target.with_suffix(".tmp")
    with ZipFile(tmp, "w") as data:
        for file in paths:
            data.writestr(ZipInfo(file.name), file.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
    tmp.replace(target)


def check_inputs(raw):
    source = json.loads(raw)
    require(source["identity"] == protocol(), "Changed continuous-rate protocol")
    actual = controls()
    saved = source["tests"]
    require(actual["cases"] == saved["cases"], "Different canonical mean or radius")
    for name in ("pulses", "rings"):
        for old, fresh in zip(saved[name], actual[name], strict=True):
            require(old.keys() == fresh.keys(), "Changed analytical controls")
            for k, val in old.items():
                if isinstance(val, float):
                    np.testing.assert_allclose(val, fresh[k], rtol=1.e-10, atol=1.e-11)
                else:
                    require(val == fresh[k], "Changed analytical design")
    return saved, source["environment"]


def summaries(rows):
    """All orientations remain visible, including excluded and unresolved groups."""
    keys = ("shape", "rings", "tolerance", "longest_km")
    metrics = ("min_dual", "min_example", "max_example", "max_dual", "ratio_lower", "ratio_upper")
    subsets = defaultdict(list)
    for row in rows:
        subsets[tuple(row[k] for k in keys)].append(row)
    for key, members in subsets.items():
        require(len(members) == len({r["seed"] for r in members}) == 3, "Different layouts")
        evidence = [r for r in members if r.get("minimum") and r.get("maximum")]
        summary = dict(zip(keys, key, strict=True))
        summary.update(generating_law=members[0]["generating_law"], true_km3=members[0]["true_km3"],
                       complete=len(evidence), resolved_ratios=sum("ratio_lower" in r for r in evidence),
                       below=sum(r.get("true_total") == "below" for r in evidence),
                       above=sum(r.get("true_total") == "above" for r in evidence))
        for status in ("feasible", "excluded", "unresolved", "failure"):
            summary[status] = sum(r["status"] == status for r in members)
        for field in metrics:
            values = [Decimal(r[field]) for r in evidence if field in r]
            summary[field+"_min"] = str(min(values)) if values else None
            summary[field+"_max"] = str(max(values)) if values else None
        yield summary


def replay(path):
    layouts = defaultdict(dict)
    conditions, broken = [], []
    with ZipFile(path) as archive:
        raw = archive.read("inputs.json")
        inputs, environment = check_inputs(raw)
        key = sha256(raw).hexdigest()
        names = ["inputs.json"]
        for label, header, problem in roster(inputs["cases"]):
            marker = label+".json"
            names.append(marker)
            row = json.loads(archive.read(marker))
            require(row["key"] == label and row["header"] == header and row["input_sha256"] == key,
                    "Wrong annular problem or source identity")
            base = dict(key=label, **header)
            if "failure" in row:
                broken.append(label)
                conditions.append(dict(**base, status="failure", failure=row["failure"]))
                continue
            check, examples = trace(problem, row["trace"])
            check["true_total"] = classification(header, check)
            require(check == row["check"], "Changed solution or primal-dual assessment")
            layout = header["shape"], header["seed"]
            layouts[layout][label] = problem, check, examples
            conditions.append(dict(**base, **check))
        require(names == archive.namelist(), "Missing or reordered certificate archive")
    comparisons = [row for each in layouts.values() for row in nested(each)]
    groups = list(summaries(conditions))
    require(len(conditions) == 288 and len(groups) == 96, "Missing contrasts")
    if not broken:
        require(len(comparisons) == 1872, "Missing nested checks")
    open_rows = [r["key"] for r in conditions if r["status"] == "unresolved"
                 or (r["status"] == "feasible" and "ratio_upper" not in r)]
    data = dict(conditions=conditions, groups=groups, nested=comparisons,
                rings=inputs["rings"], pulses=inputs["pulses"])
    return data, dict(failed=broken, unresolved=open_rows, inputs_sha256=key, environment=environment)


def table(rows):
    buffer = StringIO(newline="")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def report(output, work=None):
    path = output/ARCHIVE
    if work is not None:
        output.mkdir(parents=True, exist_ok=True)
        pack(work, path)
    tables, audit = replay(path)
    files = {ARCHIVE: digest(path)}
    for name in TABLES:
        target = output/(name+".csv")
        body = table(tables[name])
        if work is not None:
            target.write_bytes(body)
        require(body == target.read_bytes(), "Changed continuous-rate result table")
        files[target.name] = digest(target)
    receipt = dict(source=protocol(), replay=digest(Path(__file__)), files=files, **audit)
    marker = output/"receipt.json"
    if work is not None:
        write_json(marker, receipt)
    require(json.loads(marker.read_text()) == receipt, "Changed continuous-rate release")
    require(not audit["failed"], "Review numerical failures before interpreting this comparison")
    return tables, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bundle", type=Path)
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result, check = report(args.output, args.bundle)
    print("Checked", len(result["conditions"]), "annular problems and", len(result["nested"]),
          "nested comparisons with", len(check["unresolved"]), "unresolved rows")
