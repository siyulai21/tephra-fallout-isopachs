"""Audit the upper tail of archived Gaussian-mixture fallout volumes.

For each component replace the convex volume functional by its tangent in
log volume. The tangent is exactly Gaussian. This gives a lower bound on
exceedance probabilities without simulating a single field. Compare two
positive Earth quadratures to assess discretization separately.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.models.wrapped_angular.geometry import POLAR, SHAPES, basis, transported_mean
from src.empirical_isopach.models.wrapped_angular.integrate import RULES
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY, read


def cases(root):
    """Use the dataset paths from the same tree as the archived posterior files."""
    rows = json.loads((root / "data" / "datasets.json").read_text())["datasets"]
    return {r["slug"]: dict(slug=r["slug"], path=root / "data" / r["file"],
                            folder=root / "eruptions" / r["slug"] / "results" / FAMILY) for r in rows}


def shape_parameters(shape, scale):
    """Upper bound on advective log gain before geometric dilution."""
    reach, eccentricity, bearing = np.asarray(SHAPES)[np.asarray(shape) % len(SHAPES)].T
    gain = scale * (1 - np.sqrt(1 - eccentricity**2)) / (reach * (1 - eccentricity))
    return reach, eccentricity, np.rad2deg(bearing), gain


def linearized_volume(group, mean, design, area):
    """Volume at mean coefficients, unnormalised gradient and exact expectation.

    Areas are km². The original basis includes a random intercept with basis
    value 4, so the normalized gradient never vanishes for these posteriors.
    """
    conditional = np.exp(mean[group.shape] + group.beta @ design.T)
    conditional *= area * 1e-5
    variance = np.einsum("ij,ij->i", design @ group.covariance, design)
    return conditional.sum(axis=1), conditional @ design, conditional @ np.exp(variance / 2)


def tangent(regional, domain, edges, rule):
    """Integrate one fixed post-fit mixture over the full authalic disk."""
    if regional.continuation.mode not in POLAR or not np.isclose(domain.axis_scale, regional.axis):
        raise ValueError("Expected an all-bearing posterior in matching Earth coordinates")
    n = len(regional.weights)
    values = np.zeros(n)
    gradients = np.zeros((n, regional.groups[0].beta.shape[1]))
    expectation = np.zeros(n)
    order, bearings, phase = rule
    area_total = 0.
    for xy, area in earth_cells(domain, edges, order, bearings, 8., phase):
        area_total += area.sum()
        # Share transport kernels and bases across likelihood/noise groups.
        for scale in sorted({g.design[0] for g in regional.groups}):
            mean = transported_mean(xy, regional.axis, scale, regional.continuation)
            cache = {}
            for g in regional.groups:
                if g.design[0] != scale:
                    continue
                if g.design not in cache:
                    cache[g.design] = basis(xy, regional.axis, *g.design,
                                            regional.covariance, regional.continuation)
                design = cache[g.design]
                # Bound the working set when one component family dominates.
                for start in range(0, len(xy), 512):
                    block = slice(start, start + 512)
                    v, grad, expected = linearized_volume(g, mean[:, block], design[block], area[block])
                    values[g.index] += v
                    gradients[g.index] += grad
                    expectation[g.index] += expected
    np.testing.assert_allclose(area_total, np.pi * domain.rho_max**2, rtol=5.e-6)
    if not np.isfinite(expectation).all() or not np.all(values > 0):
        raise ArithmeticError("Nonfinite mixture moment or nonpositive volume")
    gradients /= values[:, None]
    sigma = np.zeros(n)
    scale_km = np.zeros(n)
    shapes = np.full(n, -1, dtype=int)
    for g in regional.groups:
        grad = gradients[g.index]
        sigma[g.index] = np.sqrt(np.einsum("ij,ij->i", grad @ g.covariance, grad))
        scale_km[g.index] = g.design[0]
        shapes[g.index] = g.shape
    if np.any(shapes < 0) or not np.all(sigma > 0):
        raise ArithmeticError("Incomplete posterior or degenerate log-volume gradient")
    reach, e, bearing, gain = shape_parameters(shapes, scale_km)
    return pd.DataFrame({
        "weight": regional.weights, "scale_km": scale_km, "reach_km": reach,
        "eccentricity": e, "bearing_deg": bearing, "dilution_block": shapes // len(SHAPES),
        "max_log_gain": gain, "at_mean_km3": values, "log_tangent_sd": sigma,
        "expected_km3": expectation,
    })


def exceedance_bounds(components, threshold):
    """Componentwise lower (Jensen) and upper (Markov) bounds for P(V>threshold)."""
    if threshold <= 0 or not np.isfinite(threshold):
        raise ValueError("Threshold must be finite and positive")
    z = (np.log(components.at_mean_km3) - np.log(threshold)) / components.log_tangent_sd
    lower = ndtr(z)
    upper = np.minimum(1., components.expected_km3 / threshold)
    return lower, upper


def summarize(components, thresholds):
    result = {"expectation_km3": np.dot(components.weight, components.expected_km3)}
    for key, value in thresholds.items():
        lo, hi = exceedance_bounds(components, value)
        result[f"lower_{key}"] = np.dot(components.weight, lo)
        result[f"upper_{key}"] = np.dot(components.weight, hi)
    return result


def archived(folder):
    """Check the native packet hashes before joining draw and posterior records."""
    report = json.loads((folder / "report.json").read_text())
    for name in ("posterior.npz", "earth-integrals.json"):
        if sha256((folder / name).read_bytes()).hexdigest() != report["artifacts_sha256"][name]:
            raise ValueError(f"Checksum failure in {folder / name}")
    integral = json.loads((folder / "earth-integrals.json").read_text())
    joint = integral["joint_volume"]
    volumes = np.asarray(joint["final_draws_km3"])
    np.testing.assert_allclose(np.quantile(volumes, [.025, .975]), report["conditional_interval95_km3"])
    dep = read(folder / "posterior.npz", report)
    if dep.source is not None or dep.params is not None:
        raise ValueError("This calculation does not cover an additional source-area model")
    domain = EarthDomain.wgs84(report["vent_lonlat"][1])
    return dep.regional, domain, integral["annulus_edges_km"], report, volumes


def audit(folder, rules=RULES):
    regional, domain, edges, report, volumes = archived(folder)
    slug = folder.parents[1].name
    thresholds = {"1e4": 1.e4, "1e6": 1.e6, "planet": 4*np.pi/3 * domain.authalic_radius_km**3}
    rows = []
    for order, bearings, phase in rules:
        components = tangent(regional, domain, edges, (order, bearings, phase))
        row = {
            "slug": slug, "input_sha256": report["input_sha256"],
            "posterior_sha256": report["artifacts_sha256"]["posterior.npz"],
            "earth_integrals_sha256": report["artifacts_sha256"]["earth-integrals.json"],
            "radial_order": order, "bearings": bearings, "phase": phase, "components": len(components),
            "draws": volumes.size, "checks_passed": report["draw_checks_passed"],
            "draw_q975_km3": np.quantile(volumes, .975), "draw_q99_km3": np.quantile(volumes, .99),
            "draw_max_km3": volumes.max(), **{f"draws_over_{k}": (volumes > v).sum() for k, v in thresholds.items()},
            **summarize(components, thresholds),
        }
        rows.append(row)
    families = []
    if slug == "mocho-enco":
        for key, group in components.groupby(["scale_km", "reach_km", "eccentricity"]):
            # Unconditional probability and moment contributions sum across families.
            families.append(dict(zip(["scale_km", "reach_km", "eccentricity"], key, strict=True),
                                 max_log_gain=group.max_log_gain.iloc[0], weight=group.weight.sum(),
                                 **summarize(group, thresholds)))
    return rows, families


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    folders = sorted((args.root / "eruptions").glob(f"*/results/{FAMILY}"))
    if args.case:
        folders = [f for f in folders if f.parents[1].name in args.case]
        if set(args.case) != {f.parents[1].name for f in folders}:
            parser.error("Unrecognized case")
    if not folders:
        parser.error("No archived eruption packets found")
    args.output.mkdir(parents=True, exist_ok=True)
    registry = cases(args.root)
    table = []
    for folder in folders:
        rows, families = audit(folder)
        source = registry[rows[0]["slug"]]["path"]
        if sha256(source.read_bytes()).hexdigest() != rows[0]["input_sha256"]:
            raise ValueError(f"Input and fitted packet disagree for {source}")
        table.extend(rows)
        print(rows[-1]["slug"], rows[-1]["expectation_km3"], rows[-1]["lower_planet"], flush=True)
        if families:
            pd.DataFrame(families).to_csv(args.output / "enco-families.csv", index=False, float_format="%.12g")
    pd.DataFrame(table).to_csv(args.output / "posterior-tails.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
