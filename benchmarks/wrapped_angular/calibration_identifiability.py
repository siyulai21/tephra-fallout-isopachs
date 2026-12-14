"""Two-point precision limits from survey geometry, ambient scatter and reporting thresholds."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import gammainc

from .calibration_design import (
    ARMS, CAP, EARTH, FIELDS, METRIC, SCATTER, SEEDS, THRESHOLD, layout, true_log_cm,
)
from .calibration_inputs import DESIGN_SHA256
from .calibration_overlap_bounds import MASS_TOL, PAD, analytic, distance
from .calibration_receipts import require
from .calibration_runs import STUDY, digest, write_json

PLAN = STUDY / "identifiability/PLAN.md"
PLAN_SHA256 = "c0a969860850e6614a25724e2b48035bb728c72054f905abeda44d4d2117d47d"
FACTORS = (.5, 1.5, 2.)
STEPS = (.002, .001)
ROUNDING = 1.e-10
FIXED = ("uncensored", "inspected", "capped", "random", "sector", "truncated")
COARSENED = ("detected", "count-control", "combined")
FILES = ("alternatives.csv", "distances.csv", "refinement.csv", "bounds.csv")


def sources():
    design = STUDY / "design.json"
    require(digest(PLAN) == PLAN_SHA256 and digest(design) == DESIGN_SHA256, "Changed two-point protocol")
    generator = Path(__file__).with_name("calibration_design.py")
    require(digest(generator) == json.loads(design.read_text())["protocol"][generator.name],
            "Different synthetic family")
    require(set(ARMS) == (set(FIXED) | set(COARSENED)) - {"combined", "uncensored"}, "Different survey arms")


def alternative(factor):
    """Change scale while fixing the p=2 pulse's central amplitude on the same finite disk."""
    _, broad = FIELDS["diffuse"]
    d = EARTH.rho_max/broad.scale
    volume = broad.volume*factor**2*gammainc(2, d/factor)/gammainc(2, d)
    return replace(broad, volume=volume, scale=broad.scale*factor)


def radial_volume(pulse):
    angles = 2.*np.pi*np.arange(64)/64.

    def integrand(r):
        return 2.e-5*np.pi*r*np.mean(np.exp(pulse.log_cm(r, angles)))

    return quad(integrand, 0., EARTH.rho_max, epsabs=1.e-10, epsrel=1.e-11)[0]


def pair(factor, seed):
    """Do not use the realized benchmark noise, measured thicknesses or any fitted predictions."""
    bearing, xy, _, masks, _ = layout(seed)
    east, north = (xy*METRIC).T
    radius = np.hypot(east, north)
    angle = np.arctan2(east, north)-bearing
    core, broad = FIELDS["diffuse"]
    modified = alternative(factor)
    new = modified.log_cm(radius, angle)
    error = new-broad.log_cm(radius, angle)-(1.-1./factor)*radius/broad.scale
    max_error = np.max(abs(error))
    require(max_error < 1.e-11, "Different site amplitude ratio")
    mu = true_log_cm("diffuse", xy, bearing)
    nu = np.logaddexp(core.log_cm(radius, angle), new)
    return mu, nu, masks, max_error


def arms(mu, nu, masks):
    for arm in FIXED:
        keep = masks.get(arm, np.ones(len(mu), bool))
        a = np.log(THRESHOLD)-ROUNDING if arm != "uncensored" else -np.inf
        b = np.log(CAP)+ROUNDING if arm == "capped" else np.inf
        yield arm, (mu[keep], nu[keep], SCATTER, a, b)


def compare(case, inputs):
    exact = analytic(*inputs)
    checks = dict(affinity_pass=bool(exact["max_affinity_error"] < MASS_TOL))
    history = []
    for h in STEPS:
        try:
            result = distance(*inputs, h)
        except (ValueError, ArithmeticError, AssertionError) as exc:
            history.append(dict(**case, h=h, error=f"{type(exc).__name__}: {exc}"))
            continue
        ok = (result["tv_low"] <= exact["analytic_ceiling"]+PAD
              and result["tv_high"] >= 1.-exact["affinity"]-PAD)
        if case["arm"] == "uncensored":
            ok &= result["tv_low"] <= exact["gaussian_tv"] <= result["tv_high"]
        history.append(dict(**case, **result, consistent=bool(ok), error=""))
    checks["grid_pass"] = all(r.get("consistent", False) for r in history)
    if checks["grid_pass"]:
        overlap = min(r["tv_high"] for r in history)-max(r["tv_low"] for r in history)
        checks.update(grid_overlap=overlap, grid_pass=overlap >= -PAD)
    if checks["grid_pass"]:
        finer = history[-1]
        checks.update(tv_low=finer["tv_low"], tv_high=finer["tv_high"],
                      refined_ceiling=min(exact["analytic_ceiling"], finer["tv_high"]))
    return dict(**case, sites=len(inputs[0]), **exact, **checks), history


def limits(gap, ceiling):
    """Consequences of common probability mass for any uniformly honest procedure."""
    require(gap >= 0. and 0. <= ceiling <= 1., "Invalid two-point distance")
    probability = max(0., .90-ceiling)
    return dict(tv_ceiling=ceiling, threshold_factor=np.exp(.5*gap),
                worst_expected_abs_log_error=.5*gap*(1.-ceiling),
                worst_error_probability=.5*(1.-ceiling), both_covered_probability=probability,
                expected_log_width=gap*probability)


def consequences(distances, alternatives, refined):
    gap = {r["factor"]: r["absolute_log_ratio"] for r in alternatives}
    for row in distances:
        basis = row["arm"]
        for arm in (basis, *COARSENED) if basis == "inspected" else (basis,):
            for method in ("analytic", "refined") if refined else ("analytic",):
                ceiling = row[f"{method}_ceiling"]
                yield dict(factor=row["factor"], layout=row["layout"], arm=arm, information=basis, method=method,
                           **limits(gap[row["factor"]], ceiling))


def study():
    sources()
    core, broad = FIELDS["diffuse"]
    original = core.volume+broad.volume
    np.testing.assert_allclose(radial_volume(core)+radial_volume(broad), original, atol=1.e-9, rtol=0.)
    alternatives, distances, iterations = [], [], []
    for factor in FACTORS:
        modified = alternative(factor)
        total = core.volume+modified.volume
        integral = radial_volume(modified)
        np.testing.assert_allclose(integral, modified.volume, atol=1.e-9, rtol=0.)
        discrepancy = []
        for seed in SEEDS:
            print(f"Layout {seed}, scale ratio {factor}", flush=True)
            mu, nu, masks, error = pair(factor, seed)
            discrepancy.append(error)
            for arm, args in arms(mu, nu, masks):
                result, history = compare(dict(factor=factor, layout=seed, arm=arm), args)
                distances.append(result)
                iterations.extend(history)
        alternatives.append(dict(
            factor=factor, scale_km=modified.scale, broad_km3=modified.volume,
            integrated_broad_km3=integral, original_km3=original, alternative_km3=total,
            absolute_log_ratio=abs(np.log(total/original)), max_site_log_ratio_error=max(discrepancy),
        ))
    valid = all(r["affinity_pass"] and r["grid_pass"] for r in distances)
    bounds = list(consequences(distances, alternatives, valid))
    return valid, [pd.DataFrame(rows) for rows in (alternatives, distances, iterations, bounds)]


def run(output, verify=False):
    valid, tables = study()
    if not verify:
        output.mkdir(parents=True, exist_ok=True)
    for name, table in zip(FILES, tables, strict=True):
        path = output / name
        if verify:
            stored = pd.read_csv(path)
            if "error" in stored:
                stored["error"] = stored["error"].astype("string").fillna("")
            pd.testing.assert_frame_equal(table, stored, rtol=1.e-9, atol=1.e-12, check_dtype=False)
        else:
            table.to_csv(path, index=False, lineterminator="\n", float_format="%.16g")
    receipt = dict(plan_sha256=PLAN_SHA256, design_sha256=DESIGN_SHA256,
                   files={key: digest(output / key) for key in FILES}, valid=bool(valid))
    if verify:
        require(receipt == json.loads((output / "receipt.json").read_text()), "Different distance receipt")
    else:
        write_json(output / "receipt.json", receipt)
    require(valid, "Check the saved discrepancies before interpreting any sharper bound")
    print(f"Checked {len(tables[1])} survey laws and {len(tables[2])} overlap brackets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.output, args.verify)
