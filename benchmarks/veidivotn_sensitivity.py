"""Reproduce the paired V1477 sensitivity tests without retuning the released fit."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.veidivotn import (
    AUDIT, COLUMNS, FITTING, GEOD, PROFILES, REPORTED, ROOT, SLUG, VENT,
    csv_bytes, fitting_bytes, json_bytes, observation, profile, read_csv,
)
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import RULES
from src.empirical_isopach.models.wrapped_angular.packet import effective_mode, read
from src.empirical_isopach.models.wrapped_angular.report import digest, engine_sha256, numerical_checks

ENGINE = "6aa38834e898f125e9d373b9a7b13b995472c4d0d5d2625573f7e304bc316abb"
INPUT = "d385f0fb8bc7ed3163a68bac332f1e6a782012cf04a9d26d7eb72a2e8b2ab450"
PACKET = ROOT / "eruptions" / SLUG / "results/wrapped-angular-covariance"
OMIT = {
    "omit-5": {"V1477-05"},
    "omit-15": {"V1477-15"},
    "omit-tops": {f"V1477-{i}" for i in range(32, 37)},
    "omit-map-conflicts": {f"V1477-{i:02d}" for i in (8, 10, 12, 26, 29, 30, 31)},
    "omit-askja": {"H16-290806", "H16-C117", "H16-X101"},
    "omit-patchy": {"H16-C117", "H16-X101"},
    "omit-x101": {"H16-X101"},
    "omit-soils": {"B21-KF", "B21-KV", "B21-RV", "B21-SD"},
    "omit-sd": {"B21-SD"},
    "omit-north": {"F09-DL"},
}
AUGMENT = OMIT["omit-askja"] | OMIT["omit-soils"] | OMIT["omit-north"]
CASES = ("principal", "survey", "literal", "metres", "survey-literal", "survey-metres",
         "northeast", "southwest", "admit-160708", *OMIT)
TESTS = ("V1477-06", *sorted(AUGMENT))


def inputs(name):
    if name not in CASES:
        raise ValueError(name)
    rows = read_csv(REPORTED)
    omit = AUGMENT if name.startswith("survey") else OMIT.get(name, set())
    rows = [r for r in rows if r["EvidenceID"] not in omit]
    if len(rows) != 43 - len(omit):
        raise ValueError("Unexpected omitted sites")
    if name.endswith(("literal", "metres")):
        disputed = next(r for r in read_csv(AUDIT / "localities.csv") if r["id"] == "V1477-06")
        raw = ">250" if name.endswith("metres") else disputed["reported_cm"]
        rows.insert(5, observation(disputed["id"], "Section 6", disputed["longitude"],
                                   disputed["latitude"], disputed["reference"], raw))
    if name == "admit-160708":
        rows.append(profile(next(r for r in read_csv(PROFILES) if r["id"] == "H16-160708")))
    if name in ("northeast", "southwest"):
        lon, lat, _ = GEOD.fwd(*VENT, 45 if name == "northeast" else 225, 7000)
        for r in rows:
            r["Vent Lon"], r["Vent Lat"] = lon, lat
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "reported.csv"
        source.write_bytes(csv_bytes(COLUMNS, rows))
        fitted = Path(tmp) / "fitted.csv"
        fitted.write_bytes(fitting_bytes(source))
        data, meta = audited_data(fitted)
    if name == "principal" and meta["input_sha256"] != INPUT:
        raise ValueError("Principal table changed")
    return data, meta


def footprint(radius, log_cm, level):
    """Area above a level, integrating all crossings in log thickness vs LAEA radius."""
    y = log_cm - np.log(level)
    if (len(radius) != len(y) or np.any(np.diff(radius) <= 0)
            or not np.isfinite(y).all() or np.any(y[-1] >= 0)):
        raise ValueError("Check radial samples and the outermost boundary")
    # Constant extension inward to the origin. Integrate each linear segment
    # including separated islands. Each angular sample carries 2π/n radians.
    r = np.r_[0., radius][:, None]
    a, b = np.vstack((y[:1], y[:-1])), y
    change = (a >= 0) != (b >= 0)
    t = np.divide(a, a - b, out=np.zeros_like(a), where=change)
    cross = r[:-1] + t * np.diff(r, axis=0)
    low = np.where(a >= 0, r[:-1], cross)
    high = np.where(b >= 0, r[1:], cross)
    return float(np.pi * np.mean(np.sum(high**2 - low**2, axis=0)))


def integrate_median(deposit, data, lat, rule, seed):
    domain = EarthDomain.wgs84(lat)
    last = float(domain.rho(data.xy).max())
    edges = np.unique([0., 3., 30., 300., last, domain.rho_max])
    order, angles, phase = rule
    volume, remote, surface = 0., 0., 0.
    rings, logs = [], []
    for low, (xy, area) in zip(edges[:-1], earth_cells(domain, edges, order, angles, 8., phase), strict=True):
        y = np.concatenate([deposit.quantiles(xy[i:i+96], [.5], prior_seed=seed)[0]
                            for i in range(0, len(xy), 96)])
        dv = float(np.exp(y) @ area * 1e-5)
        volume += dv
        if low >= 300:
            remote += dv
        surface += area.sum()
        rings.append(domain.rho(xy[::angles]))
        logs.append(y.reshape(order, angles))
    if not np.isclose(surface, np.pi*domain.rho_max**2, rtol=5e-6) or not np.isfinite(volume):
        raise ArithmeticError("Invalid global integral")
    radius, field = np.concatenate(rings), np.vstack(logs)
    return dict(km3=volume, beyond_300_km3=remote, area_1_km2=footprint(radius, field, 1.),
                area_10_km2=footprint(radius, field, 10.))


def evaluate(name, packet):
    sample, meta = inputs(name)
    vent = meta["vent_lonlat"]
    mode = effective_mode(sample.xy, vent[1])
    if name == "principal":
        report = json.loads((packet / "report.json").read_bytes())
        if (report["input_sha256"] != INPUT or report["engine_sha256"] != ENGINE
                or report["numerical_backend"] != "accelerated"
                or any(report["artifacts_sha256"][p] != digest(packet / p)
                       for p in ("posterior.npz", "earth-integrals.json"))):
            raise ValueError("Verify the V1477 packet")
        deposit = read(packet / "posterior.npz", audited_data(FITTING)[1])
        diag = report["fit"]
    else:
        deposit, _, _, diag = fit(sample, vent[1], continuation=mode)
    if (diag["training_rows"] != sample.row_ids.tolist() or deposit.regional.continuation.mode != mode
            or deposit.numerical_backend != "accelerated"):
        raise ValueError("Check model and spatial support")
    checks = numerical_checks(diag)
    estimates = [integrate_median(deposit, sample, vent[1], rule, seed)
                 for rule, seed in zip(RULES, (67957, 81119), strict=True)]
    if name == "principal":
        volumes = json.loads((packet / "earth-integrals.json").read_bytes())
        if not np.isclose(estimates[-1]["km3"], volumes["volumes_km3"][1], rtol=1e-7, atol=0.):
            raise ValueError("Released median integral not reproduced")
    sites = {r["id"]: r for r in read_csv(AUDIT / "localities.csv")}
    forward, _, _ = make_laea_transform(*vent)
    xy = np.array([forward.transform(float(sites[k]["longitude"]), float(sites[k]["latitude"]))
                   for k in TESTS])
    cm = np.exp(deposit.quantiles(xy, [.25, .5, .75], prior_seed=81119)).T
    if not np.isfinite(cm).all() or np.any(cm <= 0) or np.any(np.diff(cm, axis=1) < 0):
        raise ArithmeticError("Invalid predictions")
    return dict(run=name, engine=ENGINE, input_sha256=meta["input_sha256"], mode=mode,
                sites=len(sample.xy), checks=checks, estimates=estimates, cm=cm.tolist())


def tables(records):
    summary, probes = [], []
    for name, row in zip(CASES, records, strict=True):
        _, meta = inputs(name)
        if (row["run"] != name or row["input_sha256"] != meta["input_sha256"] or row["engine"] != ENGINE):
            raise ValueError("Wrong sensitivity result")
        coarse, fine = row["estimates"]
        summary.append(dict(run=name, sites=row["sites"], mode=row["mode"], regional_pass=row["checks"]["passed"],
                            **fine, **{"coarse_" + k: v for k, v in coarse.items()},
                            section_6_cm=row["cm"][0][1], input_sha256=row["input_sha256"]))
        for k, (q25, q50, q75) in zip(TESTS, row["cm"], strict=True):
            if name in ("principal", "survey"):
                probes.append(dict(run=name, id=k, q25_cm=q25, median_cm=q50, q75_cm=q75))
    return {"sensitivity.csv": csv_bytes(list(summary[0]), summary),
            "site-checks.csv": csv_bytes(list(probes[0]), probes)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, help="Separate scratch directory for all 19 runs")
    p.add_argument("--packet", type=Path, default=PACKET)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--only", nargs="+", choices=CASES)
    group.add_argument("--export", action="store_true", help="Collect all runs in the scratch directory")
    args = p.parse_args()
    if engine_sha256() != ENGINE or digest(FITTING) != INPUT:
        raise ValueError("Use the registered V1477 model and input revision")
    args.work.mkdir(parents=True, exist_ok=True)
    paths = {k: args.work / (k + ".json") for k in CASES}
    if args.export:
        for filename, contents in tables([json.loads(f.read_bytes()) for f in paths.values()]).items():
            (args.work / filename).write_bytes(contents)
        return
    with using_numerics("accelerated"):
        for name in args.only or CASES:
            if paths[name].exists():
                raise FileExistsError(paths[name])
            record = evaluate(name, args.packet)
            with paths[name].open("xb") as stream:
                stream.write(json_bytes(record))
            print(name, record["checks"]["passed"], record["estimates"][-1], flush=True)


if __name__ == "__main__":
    main()
