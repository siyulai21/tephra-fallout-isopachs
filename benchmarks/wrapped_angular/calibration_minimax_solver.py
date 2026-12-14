"""Generate candidate pairs and minimax estimators for complete-ring observations.

Each numerical result is a proposal. calibration_minimax can verify the archive
independently with Python's standard library, without importing this driver.
"""

import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import process_time

import numpy as np
import scipy
from scipy.optimize import linprog, minimize_scalar
from scipy.special import gammainc

from .calibration_minimax import (
    DISK, audit, check, common_report, law, roster,
)


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT/"comparisons/wrapped-angular-covariance/calibration/identifiability/mixtures"
REGISTERED = "a22e1d590feeca06b95e121b51d87a820d67a665"
EXPECTED = "bc927cdc69bf0cb87258453fe49b72ed844198e2040759105ddd963f52447b0c"
SETTINGS = dict(initial_intervals=256, checks_per_interval=10, rounds=40,
                solver="highs-ds", lp_tolerance=1.e-9, relative_refinement=2.e-7,
                relative_padding=2.e-6, common_floor=1.e-13, volume_padding=2.e-10)
D = float(DISK)


def identity():
    scripts = ["calibration_minimax.py", "calibration_minimax_solver.py", "calibration_tangent.py"]
    source = {f: sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in scripts}
    protocol = sha256((STUDY/"MINIMAX.md").read_bytes()).hexdigest()
    check(protocol == EXPECTED, "Unexpected protocol")
    return dict(protocol=protocol, registered=REGISTERED, source=source, settings=SETTINGS,
                environment=dict(numpy=np.__version__, scipy=scipy.__version__,
                                 python=platform.python_version()))


def rate_grid(survey, count):
    grid = np.expm1(np.linspace(np.log1p(float(survey.start)*D),
                                np.log1p(float(survey.end)*D), count+1))/D
    grid[0], grid[-1] = float(survey.start), float(survey.end)
    return grid


def kernel(rates):
    """Positive finite-disk volume per cm. The exact rate zero is evaluated separately."""
    rates = np.asarray(rates, dtype=float)
    total = np.full_like(rates, 1.e-5*np.pi*D*D)
    good = rates > 0
    total[good] = 2.e-5*np.pi*gammainc(2., D*rates[good])/rates[good]**2
    return total


def profiles(radii, grid):
    return np.exp(-np.outer(radii, grid))/kernel(grid)


def optimize(survey, grid):
    """Propose the two discrete laws in units of V0 and the corresponding dual."""
    radii = np.array(survey.radii, dtype=float)
    k = profiles(radii, grid)
    rho = float(survey.rho)
    scale = np.max(k, axis=1)
    scaled = k/scale[:, None]
    lower = float(survey.offset)/scale
    matrix = np.block([[scaled, -rho*scaled], [-rho*scaled, scaled]])
    n = len(grid)
    ones, zeros = np.ones(n), np.zeros(n)
    tol = SETTINGS["lp_tolerance"]
    result = linprog(
        np.r_[-ones, zeros], A_ub=matrix, b_ub=np.tile(lower, 2),
        A_eq=np.r_[zeros, ones][None], b_eq=np.ones(1), method=SETTINGS["solver"],
        options=dict(primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol),
    )
    if not result.success:
        return dict(status=int(result.status), message=result.message), None
    large, small = np.split(np.maximum(result.x, 0.), 2)
    x, z = np.split(np.maximum(-result.ineqlin.marginals, 0.), 2)
    # Removing a common coefficient preserves G and decreases H and the offset.
    c = (x-rho*z)/scale
    x, z = np.maximum(c, 0.), np.maximum(-c/rho, 0.)
    t = -float(result.eqlin.marginals[0])
    check(min(t, float(np.min(scale))) > 0 and np.isfinite(c).all(), "Invalid LP proposal")
    log = dict(status=0, iterations=int(result.nit), discrete_ratio=float(-result.fun),
               discrete_dual=float(t+survey.offset*np.sum(x+z)))
    return log, (large, small, scaled, lower, x, z, t)


def minima(survey, grid, x, z):
    """Find candidate extrema between LP grid points. This is only a search."""
    rho = float(survey.rho)
    radii = np.array(survey.radii, dtype=float)
    profile = np.array([x-rho*z, z-rho*x])
    points = np.unique(np.r_[grid, rate_grid(
        survey, SETTINGS["initial_intervals"]*SETTINGS["checks_per_interval"])])
    values = profile @ profiles(radii, points)
    candidates = []
    for weights, f in zip(profile, values, strict=True):
        local = np.flatnonzero((f[1:-1] < f[:-2]) & (f[1:-1] <= f[2:]))+1
        found = [(f[0], points[0]), (f[-1], points[-1]), (f.min(), points[f.argmin()])]

        def objective(rate):
            return (weights @ np.exp(-radii*rate))/float(kernel(rate))

        for idx in local:
            fit = minimize_scalar(objective, bounds=(points[idx-1], points[idx+1]),
                                  method="bounded", options={"xatol": 1.e-16})
            if fit.success:
                found.append((fit.fun, fit.x))
        candidates.append([(float(v), float(r)) for v, r in found])
    return candidates


def propositions(survey):
    rho = float(survey.rho)
    grid = rate_grid(survey, SETTINGS["initial_intervals"])
    tolerance = SETTINGS["relative_refinement"]
    for _ in range(SETTINGS["rounds"]):
        log, values = optimize(survey, grid)
        log.update(grid=len(grid))
        if values is None:
            yield log, None
            break
        x, z, t = values[-3:]
        first, second = minima(survey, grid, x, z)
        g, h = min(first)[0], -min(second)[0]
        additions = [r for v, r in first if v < 1.-tolerance]
        additions += [r for v, r in second if -v > t*(1.+tolerance)]
        new = np.unique(np.r_[grid, additions])
        check(g > 0. and h > 0., "Nonpositive proposal")
        alpha = (1.+SETTINGS["relative_padding"])/g
        ceiling = max(rho, h*alpha*(1.+SETTINGS["relative_padding"]))
        log.update(min_g=g, max_h=h, additions=len(new)-len(grid))
        yield log, (grid, *values[:4], x*alpha, z*alpha, ceiling)
        if len(new) == len(grid):
            break
        grid = new


def atoms(survey, grid, values):
    """Store endpoints symbolically. No LP cell outside B may enter a witness."""
    result = []
    for rate, mass in zip(grid, float(survey.minimum)*values/kernel(grid), strict=True):
        if mass <= 0.:
            continue
        exact = Q(format(rate, ".17g"))
        if rate == float(survey.start):
            exact = survey.start
        if rate == float(survey.end):
            exact = survey.end
        check(survey.start <= exact <= survey.end, "Grid escaped support")
        result.append([str(exact), format(mass, ".17g")])
    return result


def examples(survey, raw):
    """Repair potential LP violations with common atoms at row maxima."""
    grid, p, q, matrix, offsets = raw[:5]
    rho = float(survey.rho)
    size = (1.+SETTINGS["volume_padding"])/np.sum(q)
    p, q = size*p, size*q
    more, less = matrix@p, matrix@q
    gap = np.maximum(more-rho*less, less-rho*more)-offsets
    # Adding v of both laws at this ring's maximizing rate decreases both
    # scaled inequalities by (rho-1)*v, and cannot worsen any other row.
    mass = (np.maximum(0., gap)+SETTINGS["common_floor"])/(rho-1.)
    change = np.zeros_like(p)
    np.add.at(change, matrix.argmax(axis=1), mass)
    small, large = atoms(survey, grid, q+change), atoms(survey, grid, p+change)
    reports = common_report(survey, law(survey, small)[1], law(survey, large)[1])
    return dict(smaller=small, larger=large, reports=reports,
                common_volume_fraction=float(np.sum(change)))


def solve(survey):
    """Preserve incomplete attempts and verify each available side of the final proposals."""
    record = dict(survey=survey.definition(), history=[])
    proposal = None
    try:
        for log, values in propositions(survey):
            record["history"].append(log)
            if values is not None:
                proposal = values
    except (ArithmeticError, ValueError, RuntimeError) as exc:
        record["search_error"] = str(exc)
    if proposal is not None:
        x, z, t = proposal[-3:]
        record["estimator"] = dict(x=[format(v, ".17g") for v in x],
                                   z=[format(v, ".17g") for v in z],
                                   t=format(t, ".17g"))
        try:
            record["examples"] = examples(survey, proposal)
        except (ArithmeticError, ValueError) as exc:
            record["example_error"] = str(exc)
    record["checks"] = audit(survey, record)
    return record


def generate(work, key=None):
    meta = identity()
    targets = roster()
    if key:
        targets = {key: targets[key]}
    work.mkdir(parents=True, exist_ok=True)
    for j, (name, survey) in enumerate(targets.items(), 1):
        path = work/(name+".json")
        if path.exists():
            previous = json.loads(path.read_text())
            check(previous["identity"] == meta and audit(survey, previous) == previous["checks"],
                  "Stored minimax input or outcome changed")
            continue
        start = process_time()
        result = solve(survey)
        result.update(identity=meta, cpu_seconds=round(process_time()-start, 6))
        check(identity() == meta, "Minimax source changed")
        temp = path.with_suffix(".pending")
        temp.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
        temp.replace(path)
        print(f"{j}/{len(targets)}", name, "target", result["checks"]["target"],
              "CPU s", result["cpu_seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--case", choices=roster())
    args = parser.parse_args()
    generate(args.work, args.case)
