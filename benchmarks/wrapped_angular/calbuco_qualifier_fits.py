"""One restartable regional fit per Calbuco case. See qualifiers/PLAN.md.

Use a fresh output directory for a different runtime. The script never changes
the catalog, rewrites prior results or runs code from a source archive.
"""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyproj

from src.Laea import make_laea_transform
from src.empirical_isopach.core.numerics import using_numerics, current_backend
from src.empirical_isopach.models.wrapped_angular import report
from . import calbuco_qualifiers as design
from . import calibration_runs as runs
from .calbuco_qualifiers import MODE, VENT, require, legacy

SEEDS = (176989, 817849)
DRIVERS = (design, design.archive, legacy, runs)
ENDPOINTS = ("q25_map_km3", "median_map_km3", "q75_map_km3")


def identity(case, power, blob, data):
    engine = report.engine_sha256()
    require("Run the registered revision", engine == design.ENGINE)
    require("Use the accelerated backend", current_backend().name == "accelerated")
    require("Invalid case or power", case in design.COUNTS and power in (12, 13))
    threads = {
        name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    }
    require("Set each thread count to 1", set(threads.values()) == {"1"})
    paths = [
        Path(__file__),
        *[Path(m.__file__) for m in DRIVERS],
        design.ROOT / "src/empirical_isopach/core/projection.py",
        *design.SOURCES,
    ]
    return dict(
        case=case,
        power=power,
        seeds=list(SEEDS),
        backend=current_backend().name,
        covariance="wrapped",
        vent=list(VENT),
        input_sha256=sha256(blob).hexdigest(),
        events=list(design.counts(data)),
        likelihood_sha256=design.evidence_fingerprint(data),
        survey_sha256=runs.survey_hash(data),
        engine_sha256=engine,
        methods={p.resolve().relative_to(design.ROOT).as_posix(): runs.digest(p) for p in paths},
        threads=threads,
        proj=pyproj.proj_version_str,
        **runs.version_record(MODE),
    )


def completions(data, posterior, power):
    d = posterior.data
    require("Canonical observations", runs.survey_hash(d) == runs.survey_hash(data.canonical()))
    values = np.stack([part[2] for part in posterior.parts])
    require(
        "Expected two finite populations",
        values.shape == (2 << power, len(d.xy)) and np.isfinite(values).all(),
    )
    require("Changed exact readings", np.all(values[:, ~d.censored] == d.log_value[~d.censored]))
    lower, upper, both = d.lower_censored, d.censored & ~d.lower_censored, d.interval
    margins = {}
    for name, mask, endpoint, sign in (
        ("lower", lower & ~both, d.log_value, 1),
        ("upper", upper, d.log_value, -1),
        ("interval_low", both, d.log_value, 1),
        ("interval_high", both, d.interval_log_upper, -1),
    ):
        margin = float(np.min(sign * (values[:, mask] - endpoint[mask]))) if mask.any() else None
        require(name + " completion violates limit", margin is None or margin >= -1e-10)
        margins[name] = margin
    return dict(population=len(values), minimum_margin_log_cm=margins)


def check_maps(maps):
    volumes = np.asarray(maps["volumes_km3"])
    edges = np.asarray(maps["annulus_edges_km"])
    rings = np.asarray(maps["rules"][-1]["annulus_quartile_volumes_km3"])
    require("Unexpected summary", volumes.shape == (3,) and rings.shape == (len(edges) - 1, 3))
    require("Annulus order", edges[0] == 0 and np.isfinite(edges).all() and (np.diff(edges) > 0).all())
    require("Missing survey edge", maps["farthest_station_radius_km"] in edges)
    require(
        "Invalid integral",
        np.isfinite(rings).all() and (rings > 0).all() and (np.diff(rings, axis=-1) >= 0).all(),
    )
    require("Integral closure", np.allclose(volumes, rings.sum(axis=0), rtol=1e-12, atol=0))
    return dict(
        quartile_maps_km3=volumes.tolist(),
        annulus_edges_km=edges.tolist(),
        survey_radius_km=maps["farthest_station_radius_km"],
        annulus_maps_km3=rings.tolist(),
        relative_refinement=maps["relative_refinement"],
        passed=maps["passed"],
    )


def geography(deposit, ledger):
    points, bearings = legacy.geometry(ledger)
    probe = legacy.measures(deposit, points, bearings)
    rays = {
        k: ("no exceedance" if v == -1 else "at search limit" if v == legacy.KM[-1] else "interior")
        for k, v in probe.items()
        if k.endswith("_last_km")
    }
    ids = list(design.UPPER | design.LOWER | design.EXTRA)
    forward = make_laea_transform(*VENT)[0]
    coords = np.asarray(
        [forward.transform(float(ledger[k]["longitude"]), float(ledger[k]["latitude"])) for k in ids]
    )
    profiles = np.exp(deposit.quantiles(coords, [0.25, 0.5, 0.75])).T
    require(
        "Invalid spatial predictions",
        profiles.shape == (10, 3)
        and np.isfinite(profiles).all()
        and (profiles > 0).all()
        and (np.diff(profiles, axis=-1) >= 0).all(),
    )
    require(
        "Repeated probes differ",
        all(
            np.isclose(probe[k + "_median_cm"], q[1], rtol=1e-8, atol=0)
            for k, q in zip(ids, profiles, strict=True)
            if k in legacy.CHECKS
        ),
    )
    return dict(legacy=probe, ray_status=rays, signed_sites_cm=dict(zip(ids, profiles.tolist(), strict=True)))


def control(maps, probes):
    reference = design.tab(design.AUDIT / "wrapped-sensitivity.csv")[0]
    require("Unrecognized reference", reference["scenario"] == "principal")
    errors = {}
    for k, v in {**dict(zip(ENDPOINTS, maps["quartile_maps_km3"], strict=True)), **probes["legacy"]}.items():
        expected = float(reference[k])
        if k.endswith("_last_km"):
            require("Ray mismatch " + k, expected == v)
        else:
            errors[k] = abs(v / expected - 1)
    require("Historical replay outside tolerance", max(errors.values()) <= 1e-5)
    return errors


def estimate(case, power, data, ledger):
    # Same regional code for every arm. The legacy score type labels lower-only
    # entries as upper. Never use that vector for counts, conditioning or scoring.
    deposit, posterior, _, diag = runs.fitting._fit_regional(
        data, VENT[1], data, data.xy, "wrapped", power, MODE
    )
    audit = completions(data, posterior, power)
    require("Continuation changed", diag["continuation"] == MODE == deposit.regional.continuation.mode)
    require(
        "Different populations",
        [(r["seed"], r["power"]) for r in diag["corrections"]] == [(s, power) for s in SEEDS],
    )
    checks = report.numerical_checks(diag)
    print(case, power, "regional checks", checks, flush=True)
    maps = check_maps(runs.integrate(deposit, data.xy, VENT[1]))
    probes = geography(deposit, ledger)
    errors = control(maps, probes) if case == "inherited" and power == 12 else None
    return dict(
        retained=diag["retained"],
        corrections=diag["corrections"],
        numerics=checks,
        completion=audit,
        maps=maps,
        profiles=probes,
        replay_relative_errors=errors,
        passed=bool(checks["passed"] and maps["passed"]),
    )


def encode(record):
    return (json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def seal(folder, name, record):
    folder.mkdir(parents=True, exist_ok=True)
    result = encode(record)
    target = folder / name
    with NamedTemporaryFile(dir=folder) as tmp:
        tmp.write(encode(dict(record=record, sha256=sha256(result).hexdigest())))
        tmp.flush()
        os.link(tmp.name, target)


def recover(path, expected):
    wrapper = json.loads(path.read_bytes())
    record = wrapper["record"]
    require("Result digest " + path.name, wrapper["sha256"] == sha256(encode(record)).hexdigest())
    require("Wrong fit identity " + path.name, record["identity"] == expected)
    require("Unresolved fit " + path.name, record["passed"] is True)
    return record


def run(folder, case, power, inputs, ledger, verify):
    blob, data = inputs[case]
    expected = identity(case, power, blob, data)
    name = f"{case}-p{power}.json"
    path = folder / name
    if not path.exists():
        require("No completed fit " + name, not verify)
        print(name, "starting", flush=True)
        try:
            record = estimate(case, power, data, ledger)
            require("Fit code changed", expected == identity(case, power, blob, data))
        except Exception as error:
            seal(
                folder,
                name,
                dict(identity=expected, error=type(error).__name__, reason=str(error)[:600], passed=False),
            )
            raise
        seal(folder, name, dict(identity=expected, **record))
    result = recover(path, expected)
    print(name, "verified", result["maps"]["quartile_maps_km3"], flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--workbooks", type=Path, help="Optional separate directory with the UKRI-supplied sources"
    )
    p.add_argument("--case", action="append", choices=design.COUNTS)
    p.add_argument("--power", type=int, choices=(12, 13), default=12)
    action = p.add_mutually_exclusive_group(required=True)
    for mode in ("preflight", "run", "verify"):
        action.add_argument("--" + mode, action="store_true")
    args = p.parse_args()
    if args.output is None and not args.preflight:
        p.error("--output is required for fitting or verification")
    inputs, ledger = design.scenarios(args.workbooks)
    failed = []
    with using_numerics("accelerated"):
        for case in args.case or inputs:
            if args.preflight:
                record = identity(case, args.power, *inputs[case])
                print(case, record["events"], record["input_sha256"])
                continue
            try:
                run(args.output, case, args.power, inputs, ledger, args.verify)
            except (ValueError, ArithmeticError) as exc:
                print(case, type(exc).__name__, str(exc), flush=True)
                failed.append(case)
    if failed:
        raise SystemExit("Unresolved: " + ", ".join(failed))


if __name__ == "__main__":
    main()
