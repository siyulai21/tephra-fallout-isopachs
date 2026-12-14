"""Reconstruct simultaneous posterior CDF contrasts from the 29 paired moment records."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import calibration_marginal_compare as comparison
from . import calibration_occupancy as old
from .calibration_checkpoint import check_engine
from .calibration_envelopes import MODE
from .calibration_marginal_ratio import PAIRS
from .calibration_marginal_sites import CUTS, ROLES, SHAPE
from .calibration_marginals import protocol
from .calibration_receipts import bundle, require
from .calibration_runs import digest, write_json

ARCHIVE = "marginals.zip"


def controls(name, record, arrays, points):
    comparison.geometry(record, arrays)
    if record["reference"]["bounds"]:
        probabilities, checks = comparison.bounded(name, record, arrays)
    else:
        probabilities, checks = comparison.point(record, arrays, points.loc[name])
    comparison.cdf_check(probabilities[0], arrays["cuts"])
    return probabilities, checks


def single(name, arrays):
    if "quadrature" not in arrays:
        return
    for order, check in zip((24, 48, 96, 192), arrays["quadrature"]):
        for i, role in enumerate(ROLES):
            for j, label in enumerate(CUTS):
                yield dict(survey=name, role=role, threshold=label, order=order, cdf=check[i, j])


def previous():
    inputs, _ = old.source_checks()
    references = pd.read_csv(old.FIELD).set_index("survey")
    points = pd.read_csv(old.POINTS, converters={"retained_mass": float}).set_index("slug")
    require(set(inputs) == set(references.index) and set(references.status) == {"complete"}
            and len(points) == 7, "Missing previous checks")
    return inputs, references, points


def compare_reference(ref, expected, point_only):
    require(ref["input_sha256"] == expected.input_sha256
            and ref["canonical_sha256"] == expected.canonical_sha256
            and ref["archived_effective"] == expected.effective
            and ref["bounds"] == expected.archived_upper+expected.archived_intervals
            and point_only == (ref["bounds"] == 0), "Different comparison input")
    for key in ("posterior_sha256", "metadata_sha256"):
        require(len(ref[key]) == 64 and len(bytes.fromhex(ref[key])) == 32, "Missing source SHA-256")


def replay(path, earlier):
    inputs, references, points = earlier
    checks, scores, intervals, positions, quadrature = [], [], [], [], []
    metadata = {}
    signature = protocol()
    with ZipFile(path) as archive:
        raw_engine = archive.read("engine.json")
        check_engine(raw_engine, MODE)
        engine = sha256(raw_engine).hexdigest()
        members = ["engine.json"]
        for case, (name, expected) in enumerate(inputs.items()):
            marker, trace = name+".json", name+".npz"
            members.extend((marker, trace))
            record = json.loads(archive.read(marker))
            body = archive.read(trace)
            require(record["identity"] == old.identity(case, name, expected, engine, signature)
                    and record["archive"] == sha256(body).hexdigest(), "Different marginal record or metadata")
            base = dict(survey=name, case=case, bounded=name not in points.index)
            if "failure" in record:
                checks.append(dict(**base, status="generation-failure", reason=record["failure"]))
                continue
            ref = record["reference"]
            compare_reference(ref, references.loc[name], name in points.index)
            metadata[name] = ref["metadata_sha256"]
            with np.load(BytesIO(body), allow_pickle=False) as reader:
                arrays = dict(reader)
            status = "complete"
            check = dict(**base, bounds=ref["bounds"], effective=ref["archived_effective"],
                         posterior_sha256=ref["posterior_sha256"], input_sha256=expected,
                         envelopes_sha256=record["envelopes"], **record["packet"], **record["details"])
            try:
                probability, diagnostics = controls(name, record, arrays, points)
            except (ArithmeticError, ValueError, AssertionError) as exc:
                diagnostics = dict(reason=f"{type(exc).__name__}: {exc}")
                probability = (np.full(SHAPE, np.nan), np.zeros(SHAPE), np.ones(SHAPE))
                status = "check-failure"
            if max(diagnostics.get("final_change", 0.), diagnostics.get("outside", 0.)) > 1.e-7:
                status = "quadrature-failure"
                diagnostics.update(reason="One-event control disagrees")
                probability = (probability[0], np.zeros(SHAPE), np.ones(SHAPE))
            checks.append(dict(**check, status=status, **diagnostics))
            positions.extend(dict(**base, **s) for s in record["sites"])
            levels, central = comparison.comparisons(dict(**base, status=status), arrays, probability)
            scores.extend(levels)
            intervals.extend(central)
            quadrature.extend(single(name, arrays))
        require(members == archive.namelist(), "Missing or extra CDF trials")
    if len(metadata) == len(inputs):
        manifest = "".join(f"{value}  eruptions/{name}/results/wrapped-angular-covariance/report.json\n"
                           for name, value in sorted(metadata.items()))
        require(sha256(manifest.encode()).hexdigest() == old.REPORTS_HASH, "Changed survey inventory")
    data = dict(checks=pd.DataFrame(checks), sites=pd.DataFrame(positions),
                thresholds=pd.DataFrame(scores), intervals=pd.DataFrame(intervals),
                quadrature=pd.DataFrame(quadrature))
    if set(data["checks"].status) == {"complete"}:
        data["summary"], data["contrasts"] = comparison.summaries(data["thresholds"])
    return data


def report(output, work=None):
    earlier = previous()
    path = output/ARCHIVE
    if work is not None:
        output.mkdir(parents=True, exist_ok=True)
        bundle(work, earlier[0], path)
    data = replay(path, earlier)
    hashes = {ARCHIVE: digest(path)}
    for label, frame in data.items():
        target = output/(label+".csv")
        body = frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
        if work is not None:
            target.write_bytes(body)
        require(body == target.read_bytes(), f"Changed marginal {label}")
        hashes[target.name] = digest(target)
    checks = data["checks"]
    failures = checks.loc[checks.status != "complete", "survey"].tolist()
    sources = [Path(__file__), Path(comparison.__file__)]
    scripts = {s.name: digest(s) for s in sources}
    identity = dict(protocol=protocol(), files=hashes, sources=scripts, failures=failures)
    marker = output/"receipt.json"
    if work is not None:
        write_json(marker, identity)
    require(json.loads(marker.read_text()) == identity, "Changed signed marginal calculations")
    require(not failures, f"Review the retained CDF control failures: {failures}")
    require(len(checks) == 29 and checks.bounded.sum() == 22 and len(data["thresholds"]) == 1015
            and len(data["intervals"]) == len(data["sites"]) == 145, "Incomplete local CDF study")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bundle", type=Path)
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    tables = report(args.output, args.bundle)
    print("Verified", len(tables["thresholds"]), "marginal contrasts with", 22*PAIRS, "independent pairs")
