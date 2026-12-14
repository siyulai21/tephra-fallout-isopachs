"""Measure the first-screen loss under the joint event likelihood on all 29 reference surveys."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.empirical_isopach.models.wrapped_angular.regional import screen
from .calibration_blocks import load
from .calibration_checkpoint import check_engine
from .calibration_envelopes import (
    MODE, TRIALS, check_simulation, classify, evaluate, prefix, verify as verify_pilot,
)
from .calibration_events import candidate_groups
from .calibration_receipts import bundle, require
from .calibration_runs import STUDY, digest, setup_run, survey_hash, write_json
from .calibration_selection import EPS, conservative, posterior, rank
from .calibration_snapshots import CANDIDATE, check_loaded
from .calibration_tilt import ANCHORS

PLAN = STUDY / "screen/FIELD.md"
PLAN_SHA256 = "bbe46c423f7f9c2acc67dd065ae2b195e11c6fa95e765688d7657364f5cad4de"
CATALOGUE_SHA256 = "22479b413eb0311d014f1c89713550d82758c950da82f6cea6403aec987579e9"
REFERENCES = {
    STUDY / "field/outer-pairs.csv": "abccc5578206d9167d5f6e0531a02f7d0c1b9a3747465db09f40c3c2204b8330",
    STUDY / "screen/results.csv": "64e5acce80549aa2e5521e9eeede5edbaf886be9b588b6b4a9ff687ed4f3d206",
    STUDY.parent / "enco-tilt/pirehueico-subsets.csv":
        "466aa438ea37fd573434cb9a7481ccea9d14d452f7f0c164fe97ef8bcb8a9206",
}
SEED = 904763
SIMULATED = 22
LIMIT = np.log(2*2*SIMULATED/.05)
PI = "mocho-pirehueico"


def source_checks():
    require(digest(PLAN) == PLAN_SHA256, "Archive protocol changed")
    require(all(digest(path) == expected for path, expected in REFERENCES.items()),
            "Changed independent reference")
    verify_pilot(STUDY / "screen/tilt")
    pairs = pd.read_csv(STUDY / "field/outer-pairs.csv")
    inputs = dict(sorted(zip(pairs.eruption, pairs.input_sha256, strict=True)))
    require(len(inputs) == 29, "Unexpected reference edition")
    low = pd.read_csv(STUDY / "screen/results.csv", converters={"actual_loss": float})
    low = low.loc[(low.context == "archive") & (low.requested == MODE)]
    controls = {}
    for row in low.itertuples():
        require(row.input_sha256 == inputs[row.survey] and row.resolved, "Invalid low-dimensional reference")
        controls[row.survey] = dict(control_loss=row.actual_loss)
    cols = ("mass_refined", "mass_lower", "mass_upper")
    subsets = pd.read_csv(STUDY.parent / "enco-tilt/pirehueico-subsets.csv", converters={k: float for k in cols})
    [check] = subsets.loc[subsets.category == "first-screen"].itertuples()
    controls[PI] = dict(control_loss=check.mass_refined, control_low=check.mass_lower, control_high=check.mass_upper)
    require(len(controls) == 5 and controls.keys() <= inputs.keys(), "Expected five independent controls")
    return inputs, controls


def point_screen(scores):
    """Sum omitted mass directly, keeping a compact ledger of the covariance groups."""
    weights, _ = posterior(scores.ravel())
    keep = rank(weights)
    loss = weights[~keep].sum()
    result = dict(
        proposed=len(weights), selected=int(keep.sum()), screen_loss=loss,
        marginal_bound_selected=int(conservative(weights, weights).sum()),
        estimated_loss=loss, lower_loss=loss, upper_loss=loss, **prefix(weights, 1.),
        nominal=classify(loss, loss, EPS), numerical=classify(loss, loss, 2*EPS),
    )
    groups = dict(
        total=weights.reshape(scores.shape).sum(axis=1),
        omitted=(weights*~keep).reshape(scores.shape).sum(axis=1),
        selected=keep.reshape(scores.shape).sum(axis=1),
    )
    return result, groups


def exact_case(name, data, latitude):
    data = data.canonical()
    require(not data.censored.any(), "Point-only control has a bounded reading")
    pieces = []
    for means, signal, independent, prior, weight, effective in candidate_groups(data, latitude, MODE):
        pieces.append(screen(data, means, signal, independent) + prior + np.log(weight))
    values, arrays = point_screen(np.stack(pieces))
    return dict(survey=name, survey_sha256=survey_hash(data), effective=effective,
                sites=len(data.xy), upper=0, intervals=0, **values), arrays


def reference(root, record, expected):
    _, data, meta, positions, _, _, report = load(root, record)
    fit = report["fit"]
    require(expected == report["input_sha256"] and data.row_ids.tolist() == fit["training_rows"],
            "Different archived input or fitted rows")
    counts = dict(sites=len(data.xy), measured=int((~data.censored & ~data.reported_minimum).sum()),
                  at_reported_minimum=int(data.reported_minimum.sum()),
                  upper=int((data.censored & ~data.interval).sum()), interval=int(data.interval.sum()))
    require(counts == report["observations"], "Different archived observation policy")
    xy = positions.loc[data.row_ids, ["Lon", "Lat"]].to_numpy()
    repeats = int((np.unique(xy, axis=0, return_counts=True)[1] > 1).sum())
    fields = dict(input_sha256=expected, canonical_sha256=survey_hash(data.canonical()),
                  measured=counts["measured"], minima=counts["at_reported_minimum"],
                  repeated_locations=repeats, archived_upper=counts["upper"], archived_intervals=counts["interval"],
                  archived_effective=fit["continuation"], archived_proposed=fit["proposed"],
                  archived_selected=fit["refined"], archived_retained=fit["screen_mass_retained"])
    return data, meta["vent_lonlat"][1], fields


def compare(reference, result, control):
    """Report identity and control failures separately from inconclusive statistical tests."""
    ref, row = SimpleNamespace(**reference), SimpleNamespace(**result)
    same = (row.survey_sha256 == ref.canonical_sha256 and row.upper == ref.archived_upper
            and row.intervals == ref.archived_intervals
            and row.sites == ref.measured + ref.minima + row.upper + row.intervals
            and row.effective == ref.archived_effective and row.proposed == ref.archived_proposed
            and row.selected == ref.archived_selected and abs((1.-row.screen_loss) - ref.archived_retained) < 1e-10)
    checks = dict(status="complete" if same else "identity-failure")
    if control:
        inside = row.lower_loss <= control["control_loss"] <= row.upper_loss
        checks.update(**control, control_in_range=inside)
        if "control_low" in control:
            overlap = row.upper_loss >= control["control_low"] and row.lower_loss <= control["control_high"]
            checks.update(control_overlap=overlap)
            inside &= overlap
        if same and not inside:
            checks.update(status="control-failure")
    return checks


def identity(case, name, engine, expected):
    return dict(case=case, survey=name, engine_sha256=engine, input_sha256=expected, seed=SEED,
                draws_per_stratum=TRIALS, penalty=float(LIMIT), plan_sha256=PLAN_SHA256)


def experiment(root, output):
    check_loaded(CANDIDATE)
    inputs, controls = source_checks()
    source = root / "data/datasets.json"
    require(digest(source) == CATALOGUE_SHA256, "Different survey catalogue")
    indexed = {r["slug"]: r for r in json.loads(source.read_text())["datasets"]}
    require(inputs.keys() == indexed.keys(), "Inconsistent reference surveys")
    engine = setup_run(output, MODE)
    check_engine((output / "engine.json").read_bytes(), MODE)
    for case, (name, expected) in enumerate(inputs.items()):
        path, raw = (output / f"{name}.{kind}" for kind in ("json", "npz"))
        identifying = identity(case, name, engine, expected)
        if path.exists():
            record = json.loads(path.read_text())
            require(record["identity"] == identifying and record["archive_sha256"] == digest(raw),
                    f"Changed checkpoint at {path}")
            continue
        print(f"{case+1}/29 {name}", flush=True)
        record = dict(identity=identifying)
        arrays = {}
        try:
            data, latitude, ref = reference(root, indexed[name], expected)
            record["reference"] = ref
            if data.censored.any():
                result, arrays = evaluate(case, name, data, latitude, None, seed=SEED, limit=LIMIT)
            else:
                result, arrays = exact_case(name, data, latitude)
            record["result"] = {key: v.item() if isinstance(v, np.generic) else v for key, v in result.items()}
            record["checks"] = compare(ref, record["result"], controls.get(name))
        except (ValueError, ArithmeticError, AssertionError, np.linalg.LinAlgError) as exc:
            record["checks"] = dict(status="numerical-failure", error=f"{type(exc).__name__}: {exc}")
        if record["checks"]["status"] != "complete":
            print(name, record["checks"], flush=True)
        np.savez_compressed(raw, **arrays)
        record["archive_sha256"] = digest(raw)
        write_json(path, record)


def replay_point(row, data):
    total, omitted, selected = (data[k] for k in ("total", "omitted", "selected"))
    require(total.shape == omitted.shape == selected.shape == (256,) and (omitted >= 0.).all()
            and np.all(total >= omitted) and np.all((0 <= selected) & (selected <= 882))
            and selected.sum() == row.selected, "Invalid point-only group ledger")
    np.testing.assert_allclose(total.sum(), 1., rtol=0., atol=1.e-11)
    np.testing.assert_allclose([row.screen_loss, row.estimated_loss, row.lower_loss, row.upper_loss],
                               omitted.sum(), rtol=1.e-11)
    require(row.nominal == classify(row.lower_loss, row.upper_loss, EPS)
            and row.numerical == classify(row.lower_loss, row.upper_loss, 2*EPS),
            "Invalid point-only classifications")


def replay(path, inputs, controls):
    records = []
    with ZipFile(path) as package:
        engine = package.read("engine.json")
        check_engine(engine, MODE)
        names = ["engine.json"]
        for case, (name, expected) in enumerate(inputs.items()):
            marker, raw = (f"{name}.{suffix}" for suffix in ("json", "npz"))
            names.extend([marker, raw])
            record = json.loads(package.read(marker))
            archive = package.read(raw)
            require(record["identity"] == identity(case, name, sha256(engine).hexdigest(), expected)
                    and record["archive_sha256"] == sha256(archive).hexdigest(), f"Wrong receipt for {name}")
            ref, result, checks = (record.get(k, {}) for k in ("reference", "result", "checks"))
            if checks["status"] != "numerical-failure":
                require(checks == compare(ref, result, controls.get(name)) and ref["input_sha256"] == expected
                        and result["survey"] == name, f"Wrong comparison for {name}")
                row = SimpleNamespace(**result)
                with np.load(BytesIO(archive), allow_pickle=False) as data:
                    if row.upper + row.intervals:
                        check_simulation(row, data, LIMIT)
                        require(sum(result[k] for k in ANCHORS) == row.proposed, "Wrong proposal counts")
                    else:
                        replay_point(row, data)
            records.append({"case": case, "survey": name, **checks, **ref, **result})
        require(names == package.namelist(), "Wrong archived survey order")
    return pd.DataFrame(records)


def verify(output, work=None):
    inputs, controls = source_checks()
    package, table = output / "archive.zip", output / "summary.csv"
    if work is not None:
        output.mkdir(parents=True, exist_ok=True)
        bundle(work, inputs, package)
    data = replay(package, inputs, controls)
    csv = data.to_csv(index=False, float_format="%.16g", lineterminator="\n").encode()
    if work is not None:
        table.write_bytes(csv)
        write_json(output / "receipt.json", dict(plan_sha256=PLAN_SHA256, package_sha256=digest(package),
                                                  table_sha256=digest(table), seed=SEED, draws=TRIALS))
    receipt = json.loads((output / "receipt.json").read_text())
    require(receipt == dict(plan_sha256=PLAN_SHA256, package_sha256=digest(package),
                            table_sha256=digest(table), seed=SEED, draws=TRIALS)
            and csv == table.read_bytes(), "Different field summary or archive")
    failures = data.status != "complete"
    require(not failures.any(), f"Investigate before inference: {data.loc[failures, 'survey'].tolist()}")
    require((data.upper + data.intervals > 0).sum() == SIMULATED, "Unexpected number of bounded surveys")
    print(f"Replayed {len(data)} surveys, {2*TRIALS*SIMULATED} ratios and {len(controls)} controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--root", type=Path, help="Reference catalogue root for fresh simulation")
    action.add_argument("--bundle", type=Path, help="Destination for a compact replayable survey archive")
    action.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path, required=True, help="Simulation work folder or archive to verify")
    args = parser.parse_args()
    if args.root:
        experiment(args.root, args.output)
    else:
        verify(args.bundle or args.output, args.output if args.bundle else None)
