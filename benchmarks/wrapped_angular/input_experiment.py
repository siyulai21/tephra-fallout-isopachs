"""Use the same released model, checks and Earth quadrature for paired input experiments."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.european_airfall import COLUMNS, json_bytes, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from src.empirical_isopach.core.fitting import fitting_bytes
from benchmarks.wrapped_angular.median_field import footprint, rings
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import RULES
from src.empirical_isopach.models.wrapped_angular.packet import effective_mode, read
from src.empirical_isopach.models.wrapped_angular.report import digest, engine_sha256, numerical_checks

ENGINE = "6aa38834e898f125e9d373b9a7b13b995472c4d0d5d2625573f7e304bc316abb"


def inputs_from(rows, expected=None):
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "reported.csv"
        source.write_bytes(csv_bytes(COLUMNS, rows))
        fitted = Path(tmp) / "fitted.csv"
        fitted.write_bytes(fitting_bytes(source))
        data, meta = audited_data(fitted)
    if expected is not None and meta["input_sha256"] != expected:
        raise ValueError("Principal table changed")
    return data, meta


def integrate_median(deposit, data, lat, rule, seed, cuts, labels, levels, extra_edges, radial=None):
    domain = EarthDomain.wgs84(lat)
    last = float(domain.rho(data.xy).max())
    edges = np.unique([0., *extra_edges, *cuts, last, domain.rho_max])
    radii, logs = [], []
    volumes = np.zeros(len(cuts) + 1)
    for low, radius, field, dv in rings(deposit, domain, edges, rule, seed):
        volumes[np.searchsorted(cuts, low, side="right")] += dv
        radii.append(radius)
        logs.append(field)
    r, y = np.concatenate(radii), np.vstack(logs)
    areas = {f"area_{k}_km2": footprint(r, y, k) for k in levels}
    detail = radial(r, y, domain.rho_max) if radial is not None else {}
    return dict(km3=volumes.sum(), **dict(zip(labels, volumes, strict=True)), **areas, **detail)


def evaluate_run(name, packet, sample, meta, *, expected, fitting, ledger, tests,
                 cuts, labels, levels, extra_edges=(), continuation=None, diagnostic=None, radial=None):
    vent = meta["vent_lonlat"]
    mode = effective_mode(sample.xy, vent[1]) if continuation is None else continuation
    if name == "principal":
        report = json.loads((packet / "report.json").read_bytes())
        if (report["input_sha256"] != expected or report["engine_sha256"] != ENGINE
                or report["numerical_backend"] != "accelerated"
                or any(report["artifacts_sha256"][p] != digest(packet / p)
                       for p in ("posterior.npz", "earth-integrals.json"))):
            raise ValueError("Verify the release packet")
        deposit = read(packet / "posterior.npz", audited_data(fitting)[1])
        diag = report["fit"]
    else:
        deposit, _, _, diag = fit(sample, vent[1], continuation=mode)
    if (diag["training_rows"] != sample.row_ids.tolist() or deposit.regional.continuation.mode != mode
            or deposit.numerical_backend != "accelerated"):
        raise ValueError("Check model and spatial support")
    checks = numerical_checks(diag)
    estimates = [integrate_median(deposit, sample, vent[1], rule, seed, cuts, labels, levels, extra_edges, radial)
                 for rule, seed in zip(RULES, (67957, 81119), strict=True)]
    if name == "principal":
        volumes = json.loads((packet / "earth-integrals.json").read_bytes())
        if not np.isclose(estimates[-1]["km3"], volumes["volumes_km3"][1], rtol=0.01, atol=0.):
            raise ValueError("Released median integral not reproduced")
    sites = {r["id"]: r for r in read_csv(ledger)}
    forward, _, _ = make_laea_transform(*vent)
    xy = np.array([forward.transform(float(sites[k]["longitude"]), float(sites[k]["latitude"]))
                   for k in tests])
    cm = np.exp(deposit.quantiles(xy, [.25, .5, .75], prior_seed=81119)).T
    if not np.isfinite(cm).all() or np.any(cm <= 0) or np.any(np.diff(cm, axis=1) < 0):
        raise ArithmeticError("Invalid predictions")
    row = dict(run=name, engine=ENGINE, input_sha256=meta["input_sha256"], mode=mode,
               sites=len(sample.xy), checks=checks, estimates=estimates, cm=cm.tolist())
    if diagnostic is not None:
        row["diagnostic"] = diagnostic(deposit, sample, vent, sites)
    return row


def run(description, packet, cases, evaluate, tables, fitting, expected):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("work", type=Path, help="Separate scratch directory for all paired runs")
    p.add_argument("--packet", type=Path, default=packet)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--only", nargs="+", choices=cases)
    group.add_argument("--export", action="store_true", help="Collect all runs in the scratch directory")
    args = p.parse_args()
    if engine_sha256() != ENGINE or digest(fitting) != expected:
        raise ValueError("Use the registered model and input revision")
    args.work.mkdir(parents=True, exist_ok=True)
    paths = {k: args.work / (k + ".json") for k in cases}
    if args.export:
        for filename, contents in tables([json.loads(f.read_bytes()) for f in paths.values()]).items():
            (args.work / filename).write_bytes(contents)
        return
    with using_numerics("accelerated"):
        for name in args.only or cases:
            if paths[name].exists():
                raise FileExistsError(paths[name])
            record = evaluate(name, args.packet)
            with paths[name].open("xb") as stream:
                stream.write(json_bytes(record))
            print(name, record["checks"]["passed"], record["estimates"][-1], flush=True)
