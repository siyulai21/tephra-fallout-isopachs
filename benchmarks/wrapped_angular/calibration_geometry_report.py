"""Rebuild or replay 29 controlled changes to the full posterior geometry."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibration_continuation_report as earlier
from . import calibration_geometry_bounds as audit
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, write_json
from .calibration_snapshots import CANDIDATE, check_loaded


PLAN = "9d7bddfb693e0855c94d67993dce89b038474c7ebd71d22c1abe3e3729ca490d"
REFERENCE = "0223abf5c7a30b1f7721354037dda0fb657e0e051d221a5001c07416ce0e2c4b"
OUTPUT = STUDY/"screen"/"geometry"


def identity():
    audit.check_constants()
    require(digest(STUDY/"screen"/"GEOMETRY.md") == PLAN, "Changed geometry plan")
    require(digest(earlier.OUTPUT/"receipt.json") == REFERENCE, "Changed original sensitivity table")
    codes = [Path(audit.__file__), Path(__file__)]
    return dict(plan=PLAN, epsilon=audit.EPSILON, previous=REFERENCE, parent=earlier.protocol(),
                sources={p.name: digest(p) for p in codes})


def previous():
    earlier.report(earlier.OUTPUT)
    body = json.loads((earlier.OUTPUT/"continuations.json").read_text())
    require(len(body["records"]) == 29, "Different geometry count")
    return body


def generate(original, root, packets):
    """Repeat extraction of all geometric inputs before building the new evidence witnesses."""
    check_loaded(CANDIDATE)
    require(earlier.generation(root, packets) == original,
            "Newly extracted geometries differ from the original comparison")
    parent = earlier.parent
    inputs, _ = parent.source_checks()
    entries, _ = parent.registry(root, inputs)
    extra = []
    for record in original["records"]:
        name = record["survey"]
        data, _, _ = parent.reference(root, entries[name], inputs[name])
        left, right = record["saved"], record["recomputed"]
        try:
            locations = audit.extent(data.xy, left["axis"], right["axis"])
            witness = audit.original.evidence_inputs(data, left["axis"], audit.continuation(left))
            row = dict(survey=name, input_sha256=inputs[name], saved_box=witness, **locations)
        except (ArithmeticError, AssertionError, ValueError, np.linalg.LinAlgError) as exc:
            row = dict(survey=name, input_sha256=inputs[name], failure=f"{type(exc).__name__}: {exc}")
        extra.append(row)
    check_loaded(CANDIDATE)
    return dict(protocol=identity(), records=extra)


def replay(records, extras):
    require([r["survey"] for r in records] == [r["survey"] for r in extras],
            "Wrong geometry order or missing cases")
    rows = []
    for record, extra in zip(records, extras, strict=True):
        require(record["input_sha256"] == extra["input_sha256"], "Wrong observation digest")
        name = record["survey"]
        sources = {k: record[k] for k in ("input_sha256", "posterior_sha256", "metadata_sha256")}
        if "failure" in extra:
            result = dict(survey=name, status="generation-failure", failure=extra["failure"])
        else:
            try:
                result = audit.compare(record, extra)
            except (ArithmeticError, AssertionError, ValueError) as exc:
                result = dict(survey=name, status="replay-failure", failure=f"{type(exc).__name__}: {exc}")
        rows.append(dict(**result, **sources))
    return pd.DataFrame(rows)


def report(output, *, root=None, packets=None):
    protocol = identity()
    records = previous()
    supplemental = output/"additional-inputs.json"
    if root is not None:
        output.mkdir(parents=True, exist_ok=True)
        write_json(supplemental, generate(records, root, packets or root))
    extra = json.loads(supplemental.read_text())
    require(protocol == extra["protocol"] == identity(), "Changed perturbation protocol")
    frame = replay(records["records"], extra["records"])
    path = output/"bounds.csv"
    if root is not None:
        frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
    pd.testing.assert_frame_equal(frame, pd.read_csv(path), rtol=1.e-10, atol=1.e-15, check_dtype=False)
    marker = output/"receipt.json"
    failed = frame.status.str.endswith("failure")
    withheld = (frame.status != "complete") & ~failed
    complete = frame.loc[frame.status == "complete"]
    vacuous = complete.loc[complete.cdf_upper == 1., "survey"].tolist() if len(complete) else []
    receipt = dict(protocol=protocol, files={p.name: digest(p) for p in (path, supplemental)},
                   failures=frame.loc[failed, "survey"].tolist(),
                   withheld=frame.loc[withheld, "survey"].tolist(), vacuous=vacuous)
    if root is not None:
        write_json(marker, receipt)
    require(receipt == json.loads(marker.read_text()), "Changed geometric sensitivity receipt")
    require(len(frame) == 29 and not failed.any(), "Resolve numerical failures before interpretation")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--root", type=Path)
    action.add_argument("--verify", action="store_true")
    parser.add_argument("--packets", type=Path, help="Optional second root for the archived 29 packets")
    args = parser.parse_args()
    check = report(args.output, root=args.root, packets=args.packets)
    print(29-len(check["withheld"]), "of 29 geometry comparisons complete,",
          len(check["vacuous"]), "vacuous CDF bounds")
