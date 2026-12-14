"""Finite-grid proposals for continuous exponential-mixture volume bounds.

Every claimed extremum needs an independently checked feasible distribution
and a dual inequality on the full rate interval. No LP status is a certificate.
"""

from decimal import Decimal
from fractions import Fraction
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog, minimize_scalar
from scipy.special import gammainc

from .calibration_mixture_bounds import DISK, UP, primal, require, witness


D = float(DISK)
MAX_ROUNDS = 40
KINDS = ("minimum", "maximum")
LENGTHS = (19, 22, 28, 30, 36, 64, 120, 1250)
TOLERANCE = Decimal("1e-4")


def factors(beta):
    """Stable in binary64 on the search grids, including their constant end."""
    x = D*np.asarray(beta)
    factor = np.divide(gammainc(2., x), x*x, out=np.full_like(x, .5, dtype=float), where=x > 0.)
    return (2.*np.pi*1.e-5*D**2)*factor


def grid(problem, size):
    low, high = map(float, problem.domain)
    z = np.linspace(np.log1p(D*low), np.log1p(D*high), size+1)
    beta = np.expm1(z)/D
    beta[0], beta[-1] = low, high
    return beta


def starting_points(problem):
    left, right = map(float, problem.domain)
    rates = [1./length for length in LENGTHS if left <= 1./length <= right]
    return np.unique(np.r_[grid(problem, 160), rates])


def ratestring(problem, value):
    """Preserve exact rational domain endpoints even when a float rounded outwards."""
    for endpoint in problem.domain:
        if value == float(endpoint):
            return str(endpoint)
    candidate = Fraction(repr(float(value)))
    return str(max(problem.domain[0], min(candidate, problem.domain[1])))


def text(values):
    require(np.isfinite(values).all(), "Nonfinite numerical proposal")
    return [repr(float(value)) for value in values]


def linprog_candidate(problem, beta, kind, inward):
    """Scale columns by their largest relative thickness per cm of amplitude."""
    radii = np.array(problem.radii, dtype=float)
    nominal = np.array(problem.targets, dtype=float)
    x = np.exp(-np.outer(radii, beta))/nominal[:, None]
    scales = 1./x.max(axis=0)
    q = x*scales
    thickness = np.ones(len(radii))
    constraints = np.vstack((q, -q))
    sign = -1. if kind == "maximum" else 1.
    if kind == "exclude":
        objective = np.r_[np.zeros(len(beta)), 1.]
        constraints = np.column_stack((constraints, -np.ones(2*len(radii))))
        rhs = np.r_[thickness, -thickness]
    else:
        objective = sign*scales*factors(beta)
        rhs = np.r_[thickness, -thickness]+float(problem.tolerance)-inward
    with warnings.catch_warnings():
        # scipy passes the explicit single-thread request through to HiGHS.
        warnings.filterwarnings("ignore", "Unrecognized options detected.*threads", OptimizeWarning)
        result = linprog(objective, A_ub=constraints, b_ub=rhs, method="highs",
                         options={"threads": 1, "primal_feasibility_tolerance": 1.e-9,
                                  "dual_feasibility_tolerance": 1.e-9})
    status = dict(status=int(result.status), iterations=int(result.nit or 0), kind=kind, inward=inward)
    if not result.success:
        status["message"] = str(result.message)
        return status, None
    old = result.ineqlin.marginals
    coefficients = sign*(old[:len(radii)]-old[len(radii):])/nominal
    signed = result.x[:len(beta)]*scales
    atoms = [[ratestring(problem, b), repr(float(w))]
             for b, w in zip(beta, signed, strict=True) if w > 0.]
    status.update(lp_objective=sign*float(result.fun), raw_coefficients=text(coefficients), atoms=atoms)
    return status, coefficients


def search(problem, kind, beta, coefficients):
    """Find candidate rates violating the current dual. This never certifies positivity."""
    radii = np.array(problem.radii, dtype=float)
    if kind == "exclude":
        radii -= radii[0]
    sign = -1. if kind == "maximum" else 1.

    def score(rates):
        values = np.exp(-np.outer(rates, radii)) @ coefficients
        if kind != "exclude":
            values = sign*(values/factors(rates)-1.)
        return values

    candidates = np.unique(np.r_[beta, grid(problem, 2048)])
    values = score(candidates)
    peaks = np.flatnonzero((values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:])
                           & ((values[1:-1] > values[:-2]) | (values[1:-1] > values[2:])))+1
    tests = [candidates[0], candidates[-1], candidates[values.argmax()]]
    for j in peaks:
        if values[j] < 0. and values[j] < values.max()-1.e-3:
            continue
        optimum = minimize_scalar(lambda t: -float(score(t)[0]), method="bounded",
                                  bounds=(candidates[j-1], candidates[j+1]),
                                  options={"xatol": 1.e-15, "maxiter": 80})
        tests.extend((candidates[j], float(optimum.x)))
    checks = np.unique(tests)
    violations = score(checks)
    require(np.isfinite(violations).all(), "Unresolved search")
    maximum = max(0., float(violations.max()))
    return maximum, checks[violations > 1.e-8*maximum]


def corrected(problem, kind, coefficients, maximum, margin):
    """Move the outward witness away from contact. Recheck it in directed arithmetic."""
    if kind == "exclude":
        adjusted = coefficients.copy()
        adjusted[0] -= maximum+margin/float(problem.targets[0])
    else:
        sign = 1. if kind == "minimum" else -1.
        scale = 1.+sign*(maximum+margin)
        if scale <= 0.:
            return None
        adjusted = coefficients/scale
    raw = text(adjusted)
    detail = witness(problem, kind, raw)
    return dict(coefficients=raw, check=detail, margin=margin)


def interval(kind, support, proof):
    """Conservative gap calculation from the checked strings."""
    require(kind in KINDS and support["feasible"] and proof["status"] == "verified",
            "An extremum requires two valid witnesses")
    outer = Decimal(proof["objective"])
    if kind == "minimum":
        inner = Decimal(support["volume_high"])
        low, high = outer, inner
    else:
        inner = Decimal(support["volume_low"])
        low, high = inner, outer
    gap = UP.subtract(high, low)
    require(gap >= 0., "Contradiction between dual and feasible measure")
    ratio = UP.divide(gap, max(Decimal(1), inner))
    return dict(lower=str(low), upper=str(high), gap=str(gap), relative=str(ratio),
                passed=ratio <= TOLERANCE)


def propose(problem, direction, max_rounds=MAX_ROUNDS):
    """Try a primal example and a continuous dual or separating witness."""
    require(direction in KINDS and 1 <= max_rounds <= MAX_ROUNDS, "Bad objective or effort")
    beta = starting_points(problem)
    inward = min(2.e-8, .01*float(problem.tolerance))
    history = []
    mode = direction
    for j in range(max_rounds):
        record, coefficients = linprog_candidate(problem, beta, mode, inward)
        record.update(round=j+1, rates=len(beta))
        history.append(record)
        if coefficients is None:
            # Test whether exclusion is provable even if an inward proposal failed.
            if mode != "exclude":
                mode = "exclude"
                continue
            break
        feasibility = primal(problem, record["atoms"])
        record["support"] = feasibility
        maximum, additions = search(problem, mode, beta, coefficients)
        record["violation"] = maximum
        old_size = len(beta)
        beta = np.unique(np.r_[beta, additions])
        if mode == "exclude":
            if not feasibility["feasible"]:
                candidate = corrected(problem, mode, coefficients, maximum, 1.e-7)
                record["proposal"] = candidate
                if candidate["check"]["status"] == "verified":
                    return dict(status="excluded", direction=direction, history=history)
            if beta.size == old_size or feasibility["feasible"]:
                mode = direction
                inward *= .1
            continue
        if not feasibility["feasible"]:
            if not inward:
                break
            inward *= 3.
            continue
        if maximum > 2.e-6 and beta.size > old_size and j+1 < max_rounds:
            continue
        candidate = corrected(problem, mode, coefficients, maximum, 2.e-6)
        if candidate is None:
            continue
        record["proposal"] = candidate
        if candidate["check"]["status"] == "verified":
            gap = interval(mode, feasibility, candidate["check"])
            record["bracket"] = gap
            if gap["passed"]:
                return dict(status="complete", direction=direction, history=history)
        if beta.size == old_size:
            break
    return dict(status="unresolved", direction=direction, history=history)


def solve(problem):
    result = [propose(problem, "minimum")]
    if result[0]["status"] != "excluded":
        result.append(propose(problem, "maximum"))
    return result
