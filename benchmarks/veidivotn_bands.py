"""Compare the V1477 median map with implied volume bounds between published contours."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.veidivotn import FITTING, SOURCE, VENT, csv_bytes, read_csv
from benchmarks.veidivotn_sensitivity import ENGINE, INPUT, PACKET, footprint
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular.integrate import RULES
from src.empirical_isopach.models.wrapped_angular.packet import read
from src.empirical_isopach.models.wrapped_angular.report import digest, engine_sha256

LEVELS = SOURCE.with_name("isopachs.csv")
REFINEMENTS = (*RULES, (32, 288, .75))


def increments(thickness, weights, levels):
    """Layer-cake increments in km³ from cm over km², with both tails."""
    clipped = np.minimum(thickness[:, None], levels)
    through = np.column_stack((np.zeros(len(thickness)), clipped, thickness))
    return (weights @ np.diff(through, axis=1)) * 1.e-5


def limits(areas, levels):
    """At finite published endpoints, monotone areas bound each layer volume."""
    if (len(areas) != len(levels) or np.any(np.diff(areas) >= 0)
            or np.any(np.diff(levels) <= 0) or min(areas) <= 0 or min(levels) <= 0):
        raise ValueError("Check Table S.3 ordering and units")
    widths = np.diff(levels) * 1.e-5
    return widths * areas[1:], widths * areas[:-1]


def decision(pair, lo, hi):
    gap = abs(pair[1] - pair[0])
    if max(pair) < .95 * lo and gap < lo - max(pair):
        return "below"
    if min(pair) > 1.05 * hi and gap < min(pair) - hi:
        return "above"
    return "unresolved"


def measure(deposit, domain, edges, levels, rule, seed):
    order, angles, phase = rule
    bands = np.zeros(len(levels) + 1)
    rings, values = [], []
    volume, surface = 0., 0.
    for xy, area in earth_cells(domain, edges, order, angles, 8., phase):
        y = np.concatenate([deposit.quantiles(xy[i:i+96], [.5], prior_seed=seed)[0]
                            for i in range(0, len(xy), 96)])
        rings.append(domain.rho(xy[::angles]))
        values.append(y.reshape(order, angles))
        volume += np.exp(y) @ area * 1.e-5
        surface += area.sum()
        bands += increments(np.exp(y), area, levels)
    if (not np.isclose(surface, np.pi * domain.rho_max**2, rtol=5.e-6)
            or not np.isclose(bands.sum(), volume, rtol=1.e-10)
            or not np.isfinite(bands).all() or (bands < 0).any()):
        raise ArithmeticError("Invalid thickness decomposition")
    r, logs = np.concatenate(rings), np.vstack(values)
    return bands, [footprint(r, logs, level) for level in levels]


def compare(packet):
    data, meta = audited_data(FITTING)
    report = json.loads((packet / "report.json").read_bytes())
    if (report["input_sha256"] != INPUT or meta["input_sha256"] != INPUT
            or report["engine_sha256"] != ENGINE or engine_sha256() != ENGINE
            or report["numerical_backend"] != "accelerated"
            or any(report["artifacts_sha256"][p] != digest(packet / p)
                   for p in ("posterior.npz", "earth-integrals.json"))):
        raise ValueError("Use the published V1477 edition")
    deposit = read(packet / "posterior.npz", meta)
    integral = json.loads((packet / "earth-integrals.json").read_bytes())
    domain = EarthDomain.wgs84(VENT[1])
    if not np.isclose(domain.rho(data.xy).max(), integral["farthest_station_radius_km"]):
        raise ValueError("Check field support")
    source = read_csv(LEVELS)
    levels = np.array([float(row["thickness_cm"]) for row in source])
    areas = np.array([float(row["area_km2"]) for row in source])
    lower, upper = limits(areas, levels)
    results = [measure(deposit, domain, integral["annulus_edges_km"], levels, rule, seed)
               for rule, seed in zip(REFINEMENTS, (67957, 81119, 81119), strict=True)]
    if not np.isclose(results[1][0].sum(), integral["volumes_km3"][1], rtol=1.e-7, atol=0.):
        raise ArithmeticError("Check agreement with released integrated median")
    for i in range(len(levels) + 1):
        inner = 0 < i < len(levels)
        v = [row[0][i] for row in results]
        yield dict(lower_cm=levels[i-1] if i else 0., upper_cm=levels[i] if i < len(levels) else "",
                   published_area_at_upper_km2=areas[i] if i < len(levels) else "",
                   median_area_at_upper_km2=results[-1][1][i] if i < len(levels) else "",
                   min_published_km3=lower[i-1] if inner else "",
                   max_published_km3=upper[i-1] if inner else "",
                   coarse_km3=v[0], release_km3=v[1], refined_km3=v[2],
                   comparison=decision(v[1:], lower[i-1], upper[i-1]) if inner else "open")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--packet", type=Path, default=PACKET)
    args = p.parse_args()
    with using_numerics("accelerated"):
        rows = list(compare(args.packet))
    with args.output.open("xb") as stream:
        stream.write(csv_bytes(list(rows[0]), rows))


if __name__ == "__main__":
    main()
