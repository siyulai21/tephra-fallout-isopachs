"""Replay every occupied-label classification, assignment and simultaneous mass limit."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .calibration_archive_screen import PI, source_checks
from .calibration_checkpoint import check_engine
from .calibration_envelopes import MODE
from .calibration_occupancy import FIELD, PI_CHECK, POINTS, REPORTS_HASH, identity, protocol
from .calibration_occupancy_mass import STRATA, TARGETS, estimates, masses
from .calibration_occupancy_match import POPULATION, SHAPE_COUNT, TOTAL, occupancy
from .calibration_receipts import bundle, require
from .calibration_runs import STUDY, digest, write_json

ARCHIVE = "packets.zip"


def references():
    inputs, low = source_checks()
    previous = pd.read_csv(FIELD, converters={"lower_loss": float, "upper_loss": float}).set_index("survey")
    points = pd.read_csv(POINTS, converters={"retained_mass": float}).set_index("slug")
    require(set(inputs) == set(previous.index) and set(previous.status) == {"complete"}
            and len(points) == 7 and set(points.index) <= set(inputs), "Missing earlier controls")
    pirehueico = json.loads(PI_CHECK.read_text())
    table = pd.read_csv(STUDY.parent/"enco-tilt/pirehueico-subsets.csv")
    [sample] = table[table.category == "sampled"].itertuples()
    known = dict(hash=pirehueico["assignment_hash"], components=sample.components,
                 estimate=1.-sample.mass_refined, low=1.-sample.mass_upper, high=1.-sample.mass_lower)
    return inputs, previous, low, points, known


def replay_support(arrays, result, bounded):
    classes, indices, allowed, rebuilt = occupancy(
        arrays, arrays["shape"], arrays["positive"], arrays["selected"], arrays["distances"],
    )
    require(classes.shape == (TOTAL,) and int(arrays["selected"].sum()) == result["first_count"],
            "Inconsistent selection count")
    np.testing.assert_array_equal(classes, arrays["category"])
    np.testing.assert_array_equal(allowed, arrays["compatible"])
    require(all(result[key] == value for key, value in rebuilt.items()), "Changed assignment summary")
    digest_ids = None
    if result["unique"]:
        packed = np.column_stack(divmod(indices, SHAPE_COUNT)).astype("<i8")
        digest_ids = sha256(packed.tobytes()).hexdigest()
    require(result["assignment_sha256"] == digest_ids, "Changed full-label identity")
    require(len(indices) == result["slots"] and len(result["positive_each"]) == (2 if bounded else 1),
            "Missing posterior slots")
    parts = np.split(indices[arrays["positive"]] if not bounded else indices, 2 if bounded else 1)
    if bounded:
        require(len(indices) == 2*POPULATION, "Wrong bounded packet size")
        for j, p in enumerate(np.split(arrays["positive"], 2)):
            parts[j] = parts[j][p]
    require([len(x) for x in parts] == result["positive_each"]
            and [np.unique(x).size for x in parts] == result["occupied_each"],
            "Changed population-specific counts")
    require(len(result["order_excess"]) == (len(parts) if result["unique"] else 0),
            "Missing assignment order checks")


def compare(first, full, name, results, ref, previous, controls, points, pi):
    """Keep first-stage, exact point, quadrature and random-interval controls distinct."""
    earlier = previous.loc[name]
    bounded = ref["bounds"] > 0
    check = dict(
        matches=(ref["input_sha256"] == earlier.input_sha256
                 and ref["canonical_sha256"] == earlier.canonical_sha256
                 and results["effective"] == earlier.effective == ref["archived_effective"]
                 and results["first_count"] == ref["archived_selected"] == earlier.selected
                 and ref["archived_proposed"] == TOTAL
                 and abs(results["product_retained"]-ref["archived_retained"]) <= 1.e-10
                 and results["full_labels"] <= results["retained"] <= results["first_count"]),
        covariance_ok=results["covariance_check"] <= 1.e-8,
        order_ok=all(v <= 1.e-7 for v in results["order_excess"]) if results["unique"] else None,
        earlier_first_lower=earlier.lower_loss, earlier_first_upper=earlier.upper_loss,
        earlier_overlap=(first["lower"] <= earlier.upper_loss+1.e-13
                         and first["upper"] >= earlier.lower_loss-1.e-13),
    )
    flags = [check["matches"], check["covariance_ok"], check["earlier_overlap"], check["order_ok"] is not False]
    if not bounded:
        point = points.loc[name]
        same = (results["independent_count"] == results["positive_slots"] == results["retained"]
                == point.retained_components and results["between_assignments"]
                and abs(results["independent_mass"]-point.retained_mass) <= 1.e-10
                and point.input_sha256 == ref["input_sha256"]
                and results["sorted_weight_error"] is not None and results["sorted_weight_error"] <= 1.e-9
                and full["lower"]-1.e-12 <= 1.-results["independent_mass"] <= full["upper"]+1.e-12)
        check.update(point_ok=same, point_retained=point.retained_mass)
        flags.append(same)
    if name in controls:
        known = controls[name]["control_loss"]
        check.update(first_reference=known, first_reference_in_range=first["lower"] <= known <= first["upper"])
        flags.append(check["first_reference_in_range"])
    if name == PI:
        match = (results["assignment_sha256"] == pi["hash"] and results["full_labels"] == pi["components"])
        covers = full["lower"] <= pi["estimate"] <= full["upper"]
        overlap = full["lower"] <= pi["high"] and full["upper"] >= pi["low"]
        check.update(full_reference=pi["estimate"], full_reference_lower=pi["low"],
                     full_reference_upper=pi["high"], full_reference_in_range=covers,
                     full_reference_overlap=overlap, full_reference_assignment=match)
        flags.extend([match, covers, overlap])
    return dict(status="complete" if all(flags) else "check-failure", **check)


def stratum_rows(name, arrays, bounded):
    point, low, high = masses(arrays, bounded)
    counts = np.bincount(arrays["category"], minlength=STRATA)
    for i in range(STRATA):
        def finite(values):
            return float(values[i]) if np.isfinite(values[i]) else None

        yield dict(survey=name, stratum=i, components=int(counts[i]), log_envelope=finite(arrays["log_fractions"]),
                   log_evidence=finite(point), log_evidence_lower=finite(low), log_evidence_upper=finite(high))


def flat(details):
    """Use one column per population in the table. Preserve full assignment counts in the archive."""
    result = {}
    for k, v in details.items():
        if k == "assignment_counts":
            continue
        if isinstance(v, list):
            result.update({f"{k}_{i+1}": value for i, value in enumerate(v)})
        else:
            result[k] = v
    return result


def replay(path, sources):
    inputs, previous, controls, points, pi = sources
    metadata = {}
    checks, summaries, strata = [], [], []
    signature = protocol()
    with ZipFile(path) as archive:
        raw = archive.read("engine.json")
        check_engine(raw, MODE)
        engine = sha256(raw).hexdigest()
        members = ["engine.json"]
        for case, (name, expected) in enumerate(inputs.items()):
            stamp, data = name+".json", name+".npz"
            members.extend((stamp, data))
            record = json.loads(archive.read(stamp))
            body = archive.read(data)
            require(record["identity"] == identity(case, name, expected, engine, signature)
                    and record["archive"] == sha256(body).hexdigest(), "Damaged occupancy archive")
            base = dict(survey=name, case=case)
            if "failure" in record:
                checks.append(dict(**base, status="numerical-failure", error=record["failure"]))
                continue
            ref, details = record["reference"], record["details"]
            require(ref["input_sha256"] == expected, "Changed signed survey digest")
            metadata[name] = ref["metadata_sha256"]
            with np.load(BytesIO(body), allow_pickle=False) as reader:
                arrays = dict(reader)
            bounded = ref["bounds"] > 0
            replay_support(arrays, details, bounded)
            rows, diagnostics = estimates(arrays, bounded)
            review = compare(rows["first"], rows["full"], name, details, ref, previous, controls, points, pi)
            checks.append(dict(**base, **ref, **flat(details), **diagnostics, **review))
            for level in TARGETS:
                summaries.append(dict(**base, status=review["status"], level=level, bounds=ref["bounds"],
                                      **rows[level]))
            strata.extend(stratum_rows(name, arrays, bounded))
        require(members == archive.namelist(), "Unexpected occupancy archive members")
    if len(metadata) == len(inputs):
        lines = [f"{value}  eruptions/{name}/results/wrapped-angular-covariance/report.json\n"
                 for name, value in sorted(metadata.items())]
        require(sha256("".join(lines).encode()).hexdigest() == REPORTS_HASH, "Changed report identities")
    return {name: pd.DataFrame(rows) for name, rows in
            (("checks", checks), ("losses", summaries), ("strata", strata))}


def report(output, work=None):
    sources = references()
    path = output/ARCHIVE
    if work is not None:
        output.mkdir(parents=True, exist_ok=True)
        bundle(work, sources[0], path)
    tables = replay(path, sources)
    hashes = {path.name: digest(path)}
    for name, table in tables.items():
        file = output/(name+".csv")
        data = table.to_csv(index=False, float_format="%.16g", lineterminator="\n").encode()
        if work is not None:
            file.write_bytes(data)
        require(data == file.read_bytes(), f"Changed {name} verification table")
        hashes[file.name] = digest(file)
    checks = tables["checks"]
    failures = checks.loc[checks.status != "complete", "survey"].tolist()
    receipt = output/"receipt.json"
    current = dict(protocol=protocol(), replay=digest(Path(__file__)), files=hashes, failures=failures)
    if work is not None:
        write_json(receipt, current)
    require(current == json.loads(receipt.read_text()), "Changed occupancy receipt")
    require(not failures, f"Retain failed cases and diagnose before interpretation: {failures}")
    require(len(checks) == 29 and len(tables["losses"]) == 116 and len(tables["strata"]) == 290
            and (checks.bounds > 0).sum() == 22, "Missing occupancy results")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--bundle", type=Path)
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = report(args.output, args.bundle)
    print("Verified", len(result["checks"]), "packets and", result["checks"].draws.sum(), "bounded ratios")
