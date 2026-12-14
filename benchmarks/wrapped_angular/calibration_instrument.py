"""Fit one frozen saturation experiment unit at a time under the original candidate solver."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from . import calibration_runs as runs
from .calibration_design import LATITUDE, CAP, THRESHOLD
from .calibration_inputs import read
from .calibration_snapshots import check_loaded, CANDIDATE


MODE = "local-direction"
CONTROL = "single-72437-capped"
FROZEN = "a236615859840c4bba53db4d578ad71bf5eb57e8f7ed16b99ec5e71969008339"
ARCHIVE = "96e4ab8800b41f0c1484341db45d9974b9d766dc14a7ea2f657f3f4971037b30"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ceiling(inspected, capped):
    """Verify paired masks before exposing the fixed, one-metre saturation code to the solver."""
    require(CAP == 100 and THRESHOLD == 0.2, "Study thresholds")
    limit = np.log(CAP)
    high = inspected.log_value >= limit
    low = inspected.censored
    require(len(high) == 96 and high.any() and low.any() and not (high & low).any(), "Mask counts")
    for a in (inspected, capped):
        require(not (a.lower_censored | a.interval).any(), "Unexpected lower or interval reading")
        for k in ("xy", "log_sd", "row_ids", "censored"):
            require(np.array_equal(getattr(a, k), getattr(inspected, k)), "Input pairing")
    require(
        not inspected.reported_minimum.any() and np.array_equal(capped.reported_minimum, high),
        "Wrong upper-end replacements",
    )
    require(
        np.array_equal(capped.log_value, np.minimum(inspected.log_value, limit)), "Changed uncapped reading"
    )
    require(np.all(capped.log_value[low] == np.log(THRESHOLD)), "Wrong detection level")
    event = capped.reported_bounds()
    require(
        np.array_equal(event.lower_censored, high)
        and np.array_equal(event.censored, high | low)
        and not event.reported_minimum.any()
        and not event.interval.any(),
        "Incorrect event direction",
    )
    return event


def roster(path, baseline):
    require(
        runs.digest(path) == FROZEN and runs.digest(baseline) == ARCHIVE, "Wrong input or reference release"
    )
    cases, xy, _ = read(path)
    records = {name: x for name, shape, seed, arm, x in cases}
    jobs = {}
    probe_hash = hashlib.sha256(np.asarray(xy, dtype="<f8").tobytes()).hexdigest()
    with zipfile.ZipFile(baseline) as z:
        engine = hashlib.sha256(z.read("engine.json")).hexdigest()
        for name, shape, seed, arm, capped in cases:
            if arm != "capped":
                continue
            partner = f"{shape}-{seed}-inspected"
            require(name == f"{shape}-{seed}-capped" and name not in jobs, "Unexpected name")
            for key in (name, partner):
                ref = json.loads(z.read(key + ".json"))
                require(
                    ref["identity"]
                    == dict(
                        engine_sha256=engine,
                        transport=MODE,
                        latitude=float(LATITUDE),
                        survey_sha256=runs.survey_hash(records[key]),
                        probe_sha256=probe_hash,
                    )
                    and ref["mode"] == MODE
                    and ref["passed"],
                    "Reference identity",
                )
            jobs[name] = ceiling(records[partner], capped)
    require(len(jobs) == 12 and CONTROL in jobs, "Missing pair")
    return {"control": records[CONTROL], **jobs}, xy


def completion(data, posterior):
    require(runs.survey_hash(data.canonical()) == runs.survey_hash(posterior.data), "Canonical event pairing")
    d = posterior.data
    values = np.stack([part[2] for part in posterior.parts])
    require(values.shape == (8192, 96) and np.isfinite(values).all(), "Expected two complete populations")
    delta = values - d.log_value
    hi = d.censored & ~d.lower_censored
    require(np.all(delta[:, ~d.censored] == 0), "Changed exact readings")
    low_margin = float(delta[:, d.lower_censored].min()) if d.lower_censored.any() else None
    high_margin = float(-delta[:, hi].max())
    require(
        high_margin >= -1e-11 and (low_margin is None or low_margin >= -1e-11), "Outside observation bounds"
    )
    return dict(count=len(values), min_lower_margin=low_margin, min_upper_margin=high_margin)


def estimate(data, probes):
    # Same original regional calculation for both the point replay and the experimental event model.
    # The legacy summary describes any one-sided target as upper. Do not use its score labels.
    deposit, post, _, diag = runs.fitting._fit_regional(data, LATITUDE, data, data.xy, "wrapped", 12, MODE)
    audit = completion(data, post)
    require(diag["continuation"] == MODE, "Unexpected mode")
    checks = runs.numerical_checks(diag)
    maps = runs.integrate(deposit, data.xy, LATITUDE)
    joint = runs.joint_volumes(deposit, data, LATITUDE)
    cloud = np.asarray(joint.pop("final_draws_km3"))
    logs = deposit.quantiles(probes, (0.025, 0.5, 0.975))
    require(np.isfinite(logs).all() and (np.diff(logs, axis=0) >= 0).all(), "Invalid probe output")
    medians = np.asarray(maps["rules"][-1]["annulus_quartile_volumes_km3"])[:, 1]
    edges = np.asarray(maps["annulus_edges_km"])
    end = maps["farthest_station_radius_km"]
    record = dict(
        mode=diag["continuation"],
        fit_checks=checks,
        completion=audit,
        sites=len(data.xy),
        upper=int((data.censored & ~data.lower_censored).sum()),
        lower=int(data.lower_censored.sum()),
        minima=int(data.reported_minimum.sum()),
        retained=diag["retained"],
        max_radius_km=float(end),
        volumes_km3=maps["volumes_km3"],
        beyond_survey_km3=float(medians[edges[:-1] >= end].sum()),
        map_error=maps["relative_refinement"],
        map_passed=maps["passed"],
        joint_volume=joint,
        tail=runs.draw_summary(cloud),
        passed=checks["passed"] and maps["passed"] and joint["passed"],
    )
    return record, dict(draws=cloud, log_cm=logs)


def verify_control(base, record, arrays):
    with zipfile.ZipFile(base) as z:
        expected = json.loads(z.read(CONTROL + ".json"))
        raw = z.read(CONTROL + ".npz")
    require(hashlib.sha256(raw).hexdigest() == expected["archive_sha256"], "Wrong control data")
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        logged = f["log_cm"]
    for key in ("mode", "sites", "upper", "minima", "passed", "map_passed"):
        require(record[key] == expected[key], "Changed control " + key)
    for key in ("fit_checks", "joint_volume"):
        require(record[key]["passed"] == expected[key]["passed"], "Changed numerical flag")
    require(
        record["identity"]["survey_sha256"] == expected["identity"]["survey_sha256"]
        and record["tail"]["draws"] == expected["tail"]["draws"],
        "Changed control count or survey",
    )

    def difference(v, w):
        require(np.shape(v) == np.shape(w), "Changed shape")
        return float(np.max(abs(np.asarray(v) / np.asarray(w) - 1)))

    errors = dict(
        relative_map=difference(record["volumes_km3"], expected["volumes_km3"]),
        relative_joint=difference(
            record["joint_volume"]["quantiles_km3"], expected["joint_volume"]["quantiles_km3"]
        ),
        absolute_log=float(np.max(abs(arrays["log_cm"] - logged))),
    )
    require(all(0 <= e < 1e-6 for e in errors.values()), "Point control outside design tolerance")
    return errors


def unit(folder, name, data, engine, probes, verify):
    path = folder / (name + ".json")
    archive = folder / (name + ".npz")
    identity = dict(
        name=name,
        transport=MODE,
        engine_sha256=engine,
        latitude=LATITUDE,
        driver_sha256=runs.digest(Path(__file__)),
        survey_sha256=runs.survey_hash(data),
        inputs=FROZEN,
        probe_sha256=hashlib.sha256(np.asarray(probes, dtype="<f8").tobytes()).hexdigest(),
    )
    if not path.exists() and not verify:
        record, arrays = estimate(data, probes)
        check_loaded(CANDIDATE)
        require(identity["driver_sha256"] == runs.digest(Path(__file__)), "Changed driver")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            np.savez_compressed(tmp, **arrays)
        Path(tmp.name).replace(archive)
        runs.write_json(path, dict(identity=identity, archive_sha256=runs.digest(archive), **record))
    record = json.loads(path.read_bytes())
    require(
        record["identity"] == identity and record["archive_sha256"] == runs.digest(archive),
        "Incompatible unit",
    )
    with np.load(archive, allow_pickle=False) as f:
        arrays = dict(f)
    require(
        arrays["log_cm"].shape == (3, len(probes)) and record["tail"] == runs.draw_summary(arrays["draws"]),
        "Array check",
    )
    return record, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=runs.STUDY / "synthetic")
    parser.add_argument("--only", help="Select one registered name. Every fit checks the point replay.")
    op = parser.add_mutually_exclusive_group()
    op.add_argument("--preflight", action="store_true")
    op.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    check_loaded(CANDIDATE)
    baseline = args.base / (MODE + ".zip")
    jobs, probes = roster(args.base / "inputs.npz", baseline)
    require(not args.only or args.only in jobs, "Unrecognized survey")
    if args.preflight:
        for k, v in jobs.items():
            print(k, len(v.xy), int(v.lower_censored.sum()), runs.survey_hash(v))
        return
    if args.verify:
        require((args.output / "engine.json").is_file(), "Missing engine")
    engine = runs.setup_run(args.output, MODE)
    for name, data in jobs.items():
        if args.only and name not in (args.only, "control"):
            continue
        record, arrays = unit(args.output, name, data, engine, probes, args.verify)
        if name == "control":
            print("Control differences", verify_control(baseline, record, arrays))
        print(name, "verified", "pass" if record["passed"] else "warning", flush=True)
    check_loaded(CANDIDATE)


if __name__ == "__main__":
    main()
