"""Reproduce offshore, distal and island challenges to the Hunga reconstruction."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.hunga import (
    AUDIT, COLUMNS, CORES, FITTING, REPORTED, ROOT, SLUG, csv_bytes, fitting_bytes,
    json_bytes, observation, read_csv,
)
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
INPUT = "cd7320dbce411b14ed2eacf1e6effefbe34e2946cbe54d063df22e75931a9c73"
PACKET = ROOT / "eruptions" / SLUG / "results/wrapped-angular-covariance"
OMIT = {
    "land": {"TM-6"},
    "land-trace": {"TM-6"},
    "omit-117": {"HT117_tot"},
    "omit-tonumea": {"HT128"},
    "omit-76": {"HT76"},
    "omit-rain": {"HT4", "HT5", "HT7", "HT8"},
    "omit-minima": {"HT99", "HT104", "HT117_tot"},
}
CASES = ("principal", "trace", "caps", "caps-trace", "tm-log", "tm-centre", "thin",
         "ceilings", "weak-117", "airport", "omit-tongatapu", *OMIT,
         "regional-limit", "caps-regional-limit", "omit-nuku")
TESTS = ("TM-6", "Neiafu", "HT117_tot", "HT1", "HT9", "HT128", "HT76",
         "TAN-022-16", "TAN-031-20", "TAN-090-23")


def readings(name):
    if name not in CASES:
        raise ValueError(name)
    rows = read_csv(REPORTED)
    sites = {r["id"]: r for r in read_csv(AUDIT / "localities.csv")}
    omit = OMIT.get(name, set())
    if name == "omit-nuku":
        omit = {"HT104"}
    if name == "omit-tongatapu":
        omit = {r["EvidenceID"] for r in rows if r["Site"].endswith(", Tongatapu")}
        if len(omit) != 41:
            raise ValueError("Check Tongatapu group")
    changes = {"weak-117": ("HT117_tot", ">1.5"), "tm-log": ("TM-6", "1-2"),
               "tm-centre": ("TM-6", "0.5-1.5")}
    if name in changes:
        key, cm = changes[name]
        rows = [observation(sites[key], cm) if r["EvidenceID"] == key else r for r in rows]
    rows = [r for r in rows if r["EvidenceID"] not in omit]
    if len(rows) != 59 - len(omit):
        raise ValueError("Check omitted sites")
    if name in ("caps", "caps-trace", "caps-regional-limit", "thin", "ceilings"):
        for r in read_csv(CORES):
            if r["cap_cm"] == "Absent" or r["core"] == "087/21B":
                continue
            if name == "thin" and r["core"] not in ("022/16", "031/20"):
                continue
            if name == "ceilings" and r["facies_1c"] != "yes":
                continue
            site = sites["TAN-" + r["core"].replace("/", "-")]
            cm = "3.1-5.8" if r["core"] == "087/21A" else r["cap_cm"]
            rows.append(observation(site, ("<" if name == "ceilings" else "") + cm))
    if name.endswith("trace") or name == "airport":
        site = sites["HT1" if name == "airport" else "Neiafu"]
        rows.append(observation(site, site["reported_cm"]))
    if name.endswith("regional-limit"):
        rows.append(observation(sites["Neiafu"], "<0.1"))
    return rows


def inputs(name):
    rows = readings(name)
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "reported.csv"
        source.write_bytes(csv_bytes(COLUMNS, rows))
        fitted = Path(tmp) / "fitted.csv"
        fitted.write_bytes(fitting_bytes(source))
        data, meta = audited_data(fitted)
    if name == "principal" and meta["input_sha256"] != INPUT:
        raise ValueError("Principal table changed")
    return data, meta


def integrate_median(deposit, data, lat, rule, seed):
    domain = EarthDomain.wgs84(lat)
    last = float(domain.rho(data.xy).max())
    edges = np.unique([0., 3., 30., 50., 110., 300., last, domain.rho_max])
    radii, logs = [], []
    volumes = np.zeros(4)
    for low, radius, field, dv in rings(deposit, domain, edges, rule, seed):
        volumes[np.searchsorted([50., 110., 300.], low, side="right")] += dv
        radii.append(radius)
        logs.append(field)
    return dict(km3=volumes.sum(), inside_50_km3=volumes[0], band_50_110_km3=volumes[1],
                band_110_300_km3=volumes[2], beyond_300_km3=volumes[3],
                area_1_km2=footprint(np.concatenate(radii), np.vstack(logs), 1.))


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
            raise ValueError("Verify the Hunga packet")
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
        if not np.isclose(estimates[-1]["km3"], volumes["volumes_km3"][1], rtol=0.01, atol=0.):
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
        if row["run"] != name or row["input_sha256"] != meta["input_sha256"] or row["engine"] != ENGINE:
            raise ValueError("Wrong sensitivity result")
        coarse, fine = row["estimates"]
        summary.append(dict(run=name, sites=row["sites"], mode=row["mode"], regional_pass=row["checks"]["passed"],
                            **fine, **{"coarse_" + k: v for k, v in coarse.items()},
                            tm6_cm=row["cm"][0][1], neiafu_cm=row["cm"][1][1], input_sha256=row["input_sha256"]))
        present = {r["EvidenceID"] for r in readings(name)}
        for k, (q25, q50, q75) in zip(TESTS, row["cm"], strict=True):
            probes.append(dict(run=name, id=k, included=k in present,
                               q25_cm=q25, median_cm=q50, q75_cm=q75))
    return {"sensitivity.csv": csv_bytes(list(summary[0]), summary),
            "site-checks.csv": csv_bytes(list(probes[0]), probes)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, help="Separate scratch directory for all paired runs")
    p.add_argument("--packet", type=Path, default=PACKET)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--only", nargs="+", choices=CASES)
    group.add_argument("--export", action="store_true", help="Collect all runs in the scratch directory")
    args = p.parse_args()
    if engine_sha256() != ENGINE or digest(FITTING) != INPUT:
        raise ValueError("Use the registered Hunga model and input revision")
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
