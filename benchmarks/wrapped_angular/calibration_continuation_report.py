"""Check the 29 registered geometries and replay the deterministic sensitivity limits."""

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation
from src.empirical_isopach.models.wrapped_angular.packet import read
from . import calibration_continuation as audit
from . import calibration_occupancy as parent
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, write_json
from .calibration_snapshots import CANDIDATE, check_loaded


PLAN = "a2c2190eb8768377e9c57dfa1edede1114f24d389590c7bc46b415f79cc99185"
OUTPUT = STUDY/"screen"/"continuation"


def protocol():
    require(digest(STUDY/"screen"/"CONTINUATION.md") == PLAN, "Changed sensitivity registration")
    files = [Path(__file__), Path(audit.__file__)]
    return dict(plan=PLAN, parent=parent.protocol(), scripts={p.name: digest(p) for p in files})


def extract(root, packets, name, expected, entry, location):
    rel, metadata = location
    data, latitude, ref = parent.reference(root, entry, expected)
    header = json.loads((root/rel/"report.json").read_text())
    source = packets/rel/"posterior.npz"
    fingerprint = digest(source)
    require(header["artifacts_sha256"]["posterior.npz"] == fingerprint, "Different stored field")
    deposit = read(source, header)
    field = deposit.regional
    require(deposit.source is None and deposit.params is None and field.covariance == "wrapped"
            and field.continuation.mode == ref["archived_effective"], "Unexpected posterior")
    axis = EarthDomain.wgs84(latitude).axis_scale
    rebuilt = Continuation.from_training(parent.MODE, data.xy, axis)
    record = dict(survey=name, input_sha256=expected, metadata_sha256=metadata, posterior_sha256=fingerprint,
                  saved=audit.summary(field.axis, field.continuation), recomputed=audit.summary(axis, rebuilt))
    record["box"] = audit.evidence_inputs(data, axis, rebuilt)
    return record


def generation(root, packets):
    check_loaded(CANDIDATE)
    inputs, _ = parent.source_checks()
    entries, locations = parent.registry(root, inputs)
    records = []
    for name, expected in inputs.items():
        try:
            row = extract(root, packets, name, expected, entries[name], locations[name])
        except (ArithmeticError, AssertionError, ValueError, np.linalg.LinAlgError) as exc:
            row = dict(survey=name, input_sha256=expected, failure=f"{type(exc).__name__}: {exc}")
        records.append(row)
    check_loaded(CANDIDATE)
    return dict(protocol=protocol(), records=records)


def replay(body):
    require(body["protocol"] == protocol(), "Changed continuation protocol")
    inputs, _ = parent.source_checks()
    records = body["records"]
    require([r["survey"] for r in records] == list(inputs), "Changed surveys or packet order")
    rows = []
    for record in records:
        name = record["survey"]
        require(record["input_sha256"] == inputs[name], "Changed survey digest")
        base = dict(survey=name, input_sha256=record["input_sha256"])
        if "failure" in record:
            rows.append(dict(**base, status="generation-failure", failure=record["failure"]))
            continue
        try:
            details = audit.compare(record)
        except (ArithmeticError, AssertionError, ValueError) as exc:
            details = dict(status="replay-failure", failure=f"{type(exc).__name__}: {exc}")
        rows.append(dict(**base, effective=record["saved"]["mode"], posterior_sha256=record["posterior_sha256"],
                         metadata_sha256=record["metadata_sha256"], **details))
    return pd.DataFrame(rows)


def report(output, *, root=None, packets=None):
    path = output/"continuations.json"
    if root is not None:
        output.mkdir(parents=True, exist_ok=True)
        write_json(path, generation(root, packets or root))
    table = replay(json.loads(path.read_text()))
    result = output/"sensitivities.csv"
    if root is not None:
        table.to_csv(result, index=False, float_format="%.17g", lineterminator="\n")
    pd.testing.assert_frame_equal(table, pd.read_csv(result), rtol=1.e-9, atol=1.e-13, check_dtype=False)
    incomplete = table.loc[table.status != "complete", "survey"].tolist()
    receipt = dict(files={p.name: digest(p) for p in (path, result)}, protocol=protocol(), withheld=incomplete)
    marker = output/"receipt.json"
    if root is not None:
        write_json(marker, receipt)
    require(receipt == json.loads(marker.read_text()), "Changed continuation receipt")
    require(len(table) == 29, "Incomplete continuation audit")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--root", type=Path)
    action.add_argument("--verify", action="store_true")
    parser.add_argument("--packets", type=Path, help="Optional second reference for the 29 large packets")
    args = parser.parse_args()
    table = report(args.output, root=args.root, packets=args.packets)
    print("Checked", len(table), "survey geometries")
    print(table.status.value_counts().to_dict())
