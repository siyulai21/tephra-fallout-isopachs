"""Verify the stratum-by-label totals and replay every registered deterministic TV bound."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .calibration_occupancy_mass import STRATA, absent, masses
from .calibration_receipts import bundle, require
from .calibration_runs import digest, write_json
from .calibration_variation import LEVELS, SIZE, compare
from .calibration_variation_archive import PACKETS, PRIOR, protocol, references, signed, stamp, verify

ARCHIVE = "labels.zip"


def resolution(record, source, totals, bounded):
    logs = totals["log_upper"]
    weights = totals["weights"]
    require(logs.shape == (STRATA, SIZE) and weights.shape == (SIZE,), "Invalid family grid")
    error = verify(logs, weights, record, source)
    point, lower, upper = masses(source, bounded)
    support = absent(point, lower, upper, "transport")["lower"]
    comparisons = compare(lower, upper, logs, weights, support, bounded)
    return comparisons, error, support


def replay(path, inputs):
    rows, checks = [], []
    signature = protocol()
    with ZipFile(PRIOR/PACKETS) as parent, ZipFile(path) as archive:
        engine = archive.read("engine.json")
        require(engine == parent.read("engine.json"), "Changed numerical engine")
        key = sha256(engine).hexdigest()
        members = ["engine.json"]
        for name in inputs:
            original, source = signed(parent, name)
            identity = stamp(name, original, key, signature)
            marker, trace = name+".json", name+".npz"
            members.extend((marker, trace))
            status = json.loads(archive.read(marker))
            raw = archive.read(trace)
            require(status["identity"] == identity and status["archive"] == sha256(raw).hexdigest(),
                    "Changed variation archive or parent packet")
            base = dict(survey=name, bounded=identity["bounded"])
            check = dict(**base, posterior_sha256=identity["posterior_sha256"],
                         input_sha256=identity["input_sha256"], effective=original["details"]["effective"])
            if "failure" in status:
                checks.append(dict(**check, status="generation-failure", reason=status["failure"]))
                continue
            try:
                with np.load(BytesIO(raw), allow_pickle=False) as totals:
                    contrasts, delta, support = resolution(original, source, totals, identity["bounded"])
                require(abs(status["error"]-delta) <= 1.e-12, "Changed envelope reconstruction")
            except (AssertionError, ArithmeticError, ValueError) as exc:
                checks.append(dict(**check, status="replay-failure", reason=f"{type(exc).__name__}: {exc}"))
                continue
            checks.append(dict(**check, status="complete", log_envelope_error=delta))
            for level in LEVELS:
                rows.append(dict(**base, level=level, support_lower=support, **contrasts[level]))
        require(archive.namelist() == members, "Changed variation archive membership")
    return {"checks": pd.DataFrame(checks), "limits": pd.DataFrame(rows)}


def report(output, source=None):
    inputs = references()
    path = output/ARCHIVE
    if source is not None:
        output.mkdir(parents=True, exist_ok=True)
        bundle(source, inputs, path)
    tables = replay(path, inputs)
    hashes = {ARCHIVE: digest(path)}
    for name, table in tables.items():
        target = output/(name+".csv")
        data = table.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
        if source is not None:
            target.write_bytes(data)
        require(target.read_bytes() == data, "Changed deterministic TV table")
        hashes[target.name] = digest(target)
    checks = tables["checks"]
    failures = checks.loc[checks.status != "complete", "survey"].tolist()
    manifest = dict(protocol=protocol(), replay=digest(Path(__file__)), hashes=hashes, failures=failures)
    marker = output/"receipt.json"
    if source is not None:
        write_json(marker, manifest)
    require(manifest == json.loads(marker.read_text()), "Changed TV receipt")
    require(not failures, f"Review failed surveys before interpretation: {failures}")
    require(len(tables["limits"]) == 58 and checks.bounded.sum() == 22, "Incomplete TV study")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bundle", type=Path)
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = report(args.output, args.bundle)
    print("Verified", len(result["limits"]), "variation limits, 1024 masks per limit")
