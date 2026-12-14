"""Replay the probe geometry transfer and the six common-geometry controls."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import calibration_geometry_report as geometry
from . import calibration_marginal_repeat as repeat
from . import calibration_marginal_report as raw
from . import calibration_marginal_transfer as transfer
from .calibration_marginal_compare import TOL
from .calibration_marginal_sites import CUTS, ROLES, SHAPE
from .calibration_receipts import bundle, require
from .calibration_runs import digest, write_json

DEFAULT = repeat.BASE / "marginals" / "adjusted"
ARCHIVE = "repeated.zip"
NUMERICS = "102b4c954970c3c4a507617592e009bf7af1f057925cb5acb8ec0d978cc1341f"


def inputs():
    require(digest(repeat.BASE/"MARGINAL-NUMERICS.md") == NUMERICS, "Changed numerical sensitivity")
    geometry.report(geometry.OUTPUT)
    earlier = raw.report(repeat.PARENT.parent)
    bounds, original, saved = repeat.references()
    amended = transfer.apply(earlier, bounds)
    return earlier, original.set_index("survey"), amended, saved


def repeat_one(name, status, panels, earlier, original, amended):
    result, diagnostic = repeat.checks(name, status, panels)
    estimates, lower, upper = result
    left, right = np.maximum(0., lower-TOL), np.minimum(1., upper+TOL)
    require(np.all(left <= right), "Numerical sensitivity fails on stored repeat")
    before = earlier["thresholds"].loc[earlier["thresholds"].survey == name]
    after = amended["thresholds"].loc[amended["thresholds"].survey == name]
    for part in (before, after):
        require(part.role.tolist() == np.repeat(ROLES, len(CUTS)).tolist()
                and part.threshold.tolist() == list(CUTS)*len(ROLES), "Changed repeat order")
    a, b = (after[c].to_numpy().reshape(SHAPE) for c in ("full_lower", "full_upper"))
    change = estimates-before.full.to_numpy().reshape(SHAPE)
    missing = np.maximum(a-estimates, estimates-b)
    separated = np.maximum(a-right, left-b)
    details = status["details"]
    check = dict(survey=name, **details, **diagnostic,
                 same_components=original.loc[name, "components_sha256"] == details["components_sha256"],
                 max_shift=float(np.abs(change).max()), outside_estimate=int(np.sum(missing > 0.)),
                 nonoverlap=int(np.sum(separated > 0.)), gap=float(max(0., separated.max())))
    values = []
    for i, role in enumerate(ROLES):
        for j, label in enumerate(CUTS):
            values.append(dict(survey=name, role=role, threshold=label, estimate=estimates[i, j],
                               lower=left[i, j], upper=right[i, j], shift=change[i, j],
                               original_lower=a[i, j], original_upper=b[i, j],
                               estimate_outside=missing[i, j] > 0., nonoverlap=separated[i, j] > 0.))
    return check, values


def repeated(path, earlier, original, amended, saved):
    config = repeat.signature()
    surveys = repeat.NAMES
    checks, rows, quadrature = [], [], []
    with ZipFile(path) as archive, ZipFile(repeat.PARENT) as parent:
        engine = archive.read("engine.json")
        require(engine == parent.read("engine.json"), "Repeat engine changed")
        members = ["engine.json"]
        for name in surveys:
            marker, block = name+".json", name+".npz"
            members.extend([marker, block])
            status, payload = json.loads(archive.read(marker)), archive.read(block)
            previous, old = repeat.prior_record(parent, name)
            key = dict(previous["identity"], protocol=config)
            require(status["identity"] == key and status["archive"] == sha256(payload).hexdigest(),
                    "Changed control or parent")
            require("failure" not in status and status["saved"] == saved[name],
                    "Failed control or changed stored geometry")
            with np.load(BytesIO(payload), allow_pickle=False) as f:
                arrays = dict(f)
            np.testing.assert_array_equal(arrays["cuts"], old["cuts"])
            summary, detail = repeat_one(name, status, arrays, earlier, original, amended)
            checks.append(summary)
            rows.extend(detail)
            quadrature.extend(raw.single(name, arrays))
        require(archive.namelist() == members, "Wrong control roster")
    return dict(repeats=pd.DataFrame(checks), estimates=pd.DataFrame(rows),
                quadrature=pd.DataFrame(quadrature))


def counts(tables):
    rows = []
    for target, columns in (("thresholds", ("sign", "vs_001", "vs_0025")),
                            ("intervals", ("vs_nominal",)), ("contrasts", ("sign",))):
        for column in columns:
            for bounded, case in tables[target].groupby("bounded"):
                for version in ("before_", "geometry_", ""):
                    field = version+column
                    if field not in case:
                        continue
                    data = case[field].value_counts()
                    require(set(data.index) <= {"above", "below", "open"}, "Invalid decision")
                    rows.append(dict(table=target, metric=column, bounded=bounded, total=len(case),
                                     calculation=version.strip("_") or "sensitivity",
                                     above=int(data.get("above", 0)), below=int(data.get("below", 0)),
                                     open=int(data.get("open", 0))))
    return pd.DataFrame(rows)


def report(output, *, work=None, preview=False):
    args = inputs()
    amended = args[2]
    amended["decisions"] = counts(amended)
    if preview:
        return amended
    if work is not None:
        output.mkdir(parents=True, exist_ok=True)
        bundle(work, repeat.NAMES, output/ARCHIVE)
    amended.update(repeated(output/ARCHIVE, *args))
    hashes = {ARCHIVE: digest(output/ARCHIVE)}
    for label, frame in amended.items():
        name = label+".csv"
        path = output/name
        data = frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
        if work is not None:
            path.write_bytes(data)
        require(path.read_bytes() == data, f"Changed transfer output {name}")
        hashes[name] = digest(path)
    checks = amended["repeats"]
    withheld = checks.loc[checks.nonoverlap != 0, "survey"].tolist()
    paths = [Path(__file__), Path(transfer.__file__)]
    marker = dict(protocol=repeat.signature(), numerics=NUMERICS, sensitivity=TOL,
                  analysis={p.name: digest(p) for p in paths}, hashes=hashes, withheld=withheld)
    signed = output/"receipt.json"
    if work is not None:
        write_json(signed, marker)
    require(json.loads(signed.read_text()) == marker, "Transfer receipt changed")
    require(not withheld, "Resolve discrepancies in repeated CDF limits before interpretation")
    return amended


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--bundle", type=Path)
    actions.add_argument("--verify", action="store_true")
    actions.add_argument("--bounds-only", action="store_true", help="Print decision counts without repeat data")
    args = parser.parse_args()
    values = report(args.output, work=args.bundle, preview=args.bounds_only)
    print(values["decisions"].to_string(index=False))
    if "repeats" in values:
        print("Verified", len(values["estimates"]), "common-geometry controls")
