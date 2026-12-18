"""Exploratory two-group omission test on a common physical domain for Aniakchak T1."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmarks.aniakchak_1931 import AUDIT, FITTING, REPORTED, ROOT, SLUG
from benchmarks.aniakchak_1931_geodesy import table
from benchmarks.aniakchak_1931_study import verify_prefit
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.integrate import RULES
from src.empirical_isopach.models.wrapped_angular.packet import effective_mode, read
from src.empirical_isopach.models.wrapped_angular.report import digest, engine_sha256, numerical_checks

DEST = AUDIT / "reconstruction"
PACKET = ROOT / "eruptions" / SLUG / "results/wrapped-angular-covariance"
BANDS = ("within_complete", "between_radii", "beyond_principal")
CASES = ("principal", "omit-inner", "omit-outer", "complete")


def groups(data, domain):
    with REPORTED.open(newline="") as stream:
        by_row = {i: r["EvidenceID"] for i, r in enumerate(csv.DictReader(stream), 2)}
    labels = np.array([by_row[i] for i in data.row_ids])
    radius = domain.rho(data.xy)
    eligible = data.reported_minimum
    edge = radius[~eligible].max()
    inner = eligible & (radius <= edge)
    outer = eligible & (radius > edge)
    if (set(labels[inner]) != {"N03-46", "N03-47", "N03-62"}
            or set(labels[outer]) != {"N03-52", "N03-53", "N03-66"}):
        raise ValueError("Unexpected locations of the incomplete sections")
    masks = dict(zip(CASES, (np.ones_like(inner), ~inner, ~outer, ~eligible), strict=True))
    return masks, edge, radius.max()


def band_integrals(deposit, domain, edge, limit, rule, seed):
    """Median cm times km², in the survey frame even when observations are removed."""
    boundaries = [0., 3., edge, limit, 30., 300., domain.rho_max]
    order, angles, phase = rule
    bands = np.zeros(3)
    area = 0.
    for i, (xy, weight) in enumerate(earth_cells(domain, boundaries, order, angles, 8., phase)):
        area += weight.sum()
        band = (0, 0, 1, 2, 2, 2)[i]
        for start in range(0, len(xy), 96):
            take = slice(start, start + 96)
            median = deposit.quantiles(xy[take], [.5], prior_power=12, prior_seed=seed)[0]
            bands[band] += np.exp(median) @ weight[take] * 1e-5
    if not np.isclose(area, np.pi * domain.rho_max**2, rtol=5e-6) or not np.all(np.isfinite(bands)):
        raise ArithmeticError("Incomplete integration")
    return bands


def run(packet):
    verify_prefit()
    data, meta = audited_data(FITTING)
    lat = meta["vent_lonlat"][1]
    domain = EarthDomain.wgs84(lat)
    masks, edge, limit = groups(data, domain)
    for name, keep in masks.items():
        sample = data.subset(np.flatnonzero(keep))
        mode = effective_mode(sample.xy, lat)
        if name == "principal":
            report = json.loads((packet / "report.json").read_bytes())
            if (report["engine_sha256"] != engine_sha256() or report["numerical_backend"] != "accelerated"
                    or report["artifacts_sha256"]["posterior.npz"] != digest(packet / "posterior.npz")):
                raise ValueError("Check release engine and posterior")
            deposit, diag = read(packet / "posterior.npz", meta), report["fit"]
        else:
            deposit, _, _, diag = fit(sample, lat, continuation=mode)
        if (diag["training_rows"] != sample.row_ids.tolist() or mode != "local-direction"
                or deposit.regional.continuation.mode != mode):
            raise ValueError(f"Recheck membership and effective mode at {name}")
        for rule, seed in zip(RULES, (67957, 81119), strict=True):
            bands = band_integrals(deposit, domain, edge, limit, rule, seed)
            print(name, rule, bands, bands.sum(), flush=True)
            yield dict(run=name, sites=len(sample.xy), order=rule[0], bearings=rule[1],
                       complete_radius_km=edge, principal_radius_km=limit,
                       regional_passed=bool(numerical_checks(diag)["passed"]),
                       **dict(zip(BANDS, map(float, bands), strict=True)), total_km3=float(bands.sum()))


def contrasts(totals):
    """Changes for dropping a group first and last, and then their order average."""
    full, no_inner, no_outer, neither = [totals[k] for k in CASES]
    return {"inner": (no_inner-full, neither-no_outer), "outer": (no_outer-full, neither-no_inner)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=PACKET)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with using_numerics("accelerated"):
        result = table(run(args.packet))
    with args.output.open("xb") as stream:
        stream.write(result)
