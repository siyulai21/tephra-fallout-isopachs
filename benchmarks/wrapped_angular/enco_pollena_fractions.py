"""Coherent complementary fraction laws for a lognormal-mixture total.

Only training shares and the revealed thickness enter the law. The target
sum is an evaluation argument of the final CDF, never a training input.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import comb, factorial

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import erfcx, log_ndtr, logsumexp

from .enco_pollena_mask import RATIOS, continuous, discrete


GRID = tuple(product(range(1, 7), repeat=2))
FIXED = dict(uniform=((1, 1),), main_high=((3, 1),), ash_high=((1, 3),))
NAMES = ("threshold", *FIXED, "fitted", "weighted_ratios", "empirical", "point")
LIMIT = 1.e5
TOL = 1.e-8


def constant(a, b):
    """Exact reciprocal of the beta function for integer parameters."""
    return factorial(a+b-1)//(factorial(a-1)*factorial(b-1))


def fit_shapes(main, total):
    """Maximize the training-share product exactly with uniform tie mixing."""
    if len(main) != len(total):
        raise ValueError("Mismatched training share arrays")
    if not len(main):
        return FIXED["uniform"]
    m, s = Fraction(1), Fraction(1)
    for i, t in zip(main, total, strict=True):
        if not (int(i) == i and int(t) == t and 0 <= i <= t and t > 0):
            raise ValueError("Use integral training observations in [0, total]")
        f = Fraction(int(i), int(t))
        m *= f
        s *= 1-f
    values = {k: constant(*k)**len(main)*m**(k[0]-1)*s**(k[1]-1) for k in GRID}
    best = max(values.values())
    return tuple(k for k in GRID if values[k] == best)


def reflected(shapes):
    return tuple(sorted((b, a) for a, b in shapes))


def laws(fitted, part):
    if part not in ("main", "ash") or not fitted or not set(fitted).issubset(GRID):
        raise ValueError("Require a registered reveal and nonempty fitted mixture")
    result = dict(**FIXED, fitted=fitted)
    return {k: reflected(v) if part == "ash" else v for k, v in result.items()}


def coefficients(shapes):
    """Polynomial coefficients, averaging tied densities before conditioning."""
    if not shapes or not set(shapes).issubset(GRID):
        raise ValueError("Expected a mixture from the integer beta grid")
    net = np.zeros(max(a+b for a, b in shapes), dtype=int)
    absolute = np.zeros_like(net)
    for a, b in shapes:
        for k in range(b):
            size = constant(a, b)*comb(b-1, k)
            net[a+k] += (-1)**k*size
            absolute[a+k] += size
    return np.array([net, absolute], dtype=np.longdouble)/len(shapes)


def normal_data(fc):
    if (fc.logw.ndim != 1 or not len(fc.logw) or fc.mu.shape != fc.logw.shape
            or fc.var.shape != fc.logw.shape or not np.all(np.isfinite((fc.logw, fc.mu, fc.var)))
            or np.any(fc.var <= 0.) or abs(logsumexp(fc.logw)) > 1.e-10):
        raise ValueError("Require a normalized, finite Gaussian mixture with positive variances")
    return fc.logw-.5*np.log(2.*np.pi*fc.var), .5/fc.var


def moments(fc, ell, levels, highest):
    """Log H_r(x), including r=0 for threshold completion.

    For a large positive tail argument t=(x−mu+rv)/sd, expand
    r(ell−mu)+r²v/2−t²/2 as r(ell−x)−(x−mu)²/(2v).
    """
    if (levels.ndim != 1 or not np.isfinite(levels).all() or not np.isfinite(ell)
            or np.any(levels < ell) or not 0 <= highest <= 11):
        raise ValueError("Invalid reveal, ratio levels or polynomial degree")
    sd = np.sqrt(fc.var)
    out = np.empty((highest+1, len(levels)))
    for r in range(highest+1):
        shift = r*fc.var
        base = fc.logw+r*(ell-fc.mu+.5*shift)
        for j, x in enumerate(levels):
            t = (x-fc.mu+shift)/sd
            value = base+log_ndtr(-t)
            far = t > 30.
            if far.any():
                u = (x-fc.mu[far])/sd[far]
                value[far] = (fc.logw[far]+r*(ell-x)-.5*u*u+np.log(erfcx(t[far]/np.sqrt(2.)))-np.log(2.))
            out[r, j] = logsumexp(value)
    if not np.isfinite(out).all() or np.any(out > 1.e-10):
        raise ArithmeticError("Invalid log moment of a fraction")
    return out


@dataclass
class Conditional:
    log_normalizer: float
    log_survival: np.ndarray
    largest_condition: float


def signed(log_moments, model):
    """Combine signed incomplete moments on a common scale in extended precision."""
    n = model.shape[1]
    required = model[1] > 0.
    if len(log_moments) < n or not required.any():
        raise ValueError("Polynomial moments missing")
    selected = log_moments[:n][required].astype(np.longdouble)
    shift = selected.max(axis=0)
    mass, gross = model[:, required]@np.exp(selected-shift)
    if np.any(mass <= 0.) or not np.isfinite(mass).all():
        raise ArithmeticError("Nonpositive signed fraction integral. Require positive quadrature.")
    condition = float((gross/mass).max())
    logs = np.log(mass)+shift
    lp = np.asarray(logs[1:]-logs[0], dtype=float)
    if condition > LIMIT or not np.isfinite(lp).all() or np.any(lp > 1.e-10):
        raise ArithmeticError(f"Unresolved integral at condition {condition:.12g}. Require positive quadrature.")
    return Conditional(float(logs[0]), np.minimum(lp, 0.), condition)


def continuous_laws(fc, ell, levels, options):
    """Use the same moment array for all candidate complementary fraction laws."""
    normal_data(fc)
    coef = {k: coefficients(v) for k, v in options.items()}
    highest = max(a.shape[1] for a in coef.values())-1
    table = moments(fc, ell, np.r_[ell, levels], highest)
    result = {k: signed(table, c) for k, c in coef.items()}
    result["threshold"] = signed(table, np.ones((2, 1), dtype=np.longdouble))
    return result


def density(log_total, mu, logs, precision):
    return logsumexp(logs-precision*(log_total-mu)**2)


def weighted(fc, total, part, peer_total, peer_part, uniform):
    """Condition the empirical share distribution on an actual positive part.

    Repeated training fractions retain their multiplicity. All discrete
    comparisons are integer cross products, including CDF ties.
    """
    a, b = np.asarray(peer_total, dtype=np.int64), np.asarray(peer_part, dtype=np.int64)
    if (a.ndim != 1 or b.shape != a.shape or np.any(b < 0) or np.any(a < b)
            or np.any(a <= 0) or not total >= part > 0):
        raise ValueError("Invalid complete or masked observation")
    keep = b > 0
    if not keep.any():
        return (*continuous(uniform.log_survival), uniform.log_normalizer, True)
    a, b = a[keep], b[keep]
    logs, precision = normal_data(fc)
    ell = np.log(part)
    terms = np.array([density(ell+np.log(r), fc.mu, logs, precision) for r in a/b])
    denom = logsumexp(terms)
    if not np.isfinite(denom):
        raise ArithmeticError("The empirical conditioning density vanished")
    weights = np.exp((terms-denom).astype(np.longdouble))
    weights /= weights.sum()
    above = a[:, None]*4 > b[:, None]*(RATIOS*4).astype(int)
    probs = np.asarray(weights@above, dtype=float)
    compare = a*part-b*total
    before, through = weights[compare < 0].sum(), weights[compare <= 0].sum()

    def contains(p):
        # The generalized inverse reaches 1−p at a smaller atom if the
        # left CDF already equals that endpoint.
        return bool(through >= p and before < 1.-p)

    output = dict(cdf_left=float(before), cdf_right=float(through), covered_50=contains(.25),
                  covered_95=contains(.025), log_min_probability=None, underflowed=0)
    return probs, output, float(denom-np.log(len(peer_total))), False


def positive(fc, ell, levels, options):
    """Independent adaptive integral of nonnegative densities, with no polynomial expansion."""
    logs, precision = normal_data(fc)
    peaks = logs-precision*np.maximum(0., ell-fc.mu)**2
    scale = float(peaks.max())
    offsets = np.asarray(levels)-ell
    if np.any(offsets < 0.) or not np.isfinite(offsets).all():
        raise ValueError("Invalid check thresholds")
    items = list(options.values())

    def integrand(t):
        normal = np.exp(logs-precision*(ell+t-fc.mu)**2-scale).sum()
        if not normal:
            return np.zeros((len(items), 1+len(offsets)))
        h = -np.expm1(-t)
        values = [sum(constant(a, b)*np.exp(-a*t)*h**(b-1) for a, b in shapes)/len(shapes)
                  for shapes in items]
        return (normal*np.array(values))[:, None]*np.r_[True, t >= offsets][None, :]

    # Put a few extra knots around the highest-density training component.
    j = peaks.argmax()
    knots = fc.mu[j]-ell+np.sqrt(fc.var[j])*np.array([-4., -1., 0., 1., 4.])
    points = np.unique(np.r_[offsets, knots[knots > 0.]])
    estimates, error, status = quad_vec(integrand, 0., np.inf, epsabs=1.e-14, epsrel=1.e-11,
                                        points=points, norm="max", full_output=True)
    if (not status.success or not np.isfinite(estimates).all() or np.any(estimates[:, 0] <= 0.)
            or np.any(estimates[:, 1:] < 0.)):
        raise ArithmeticError(f"Unresolved positive quadrature. {status.message}")
    budget = error/estimates[:, 0].min()
    if budget > TOL:
        raise ArithmeticError(f"Investigate relative quadrature error {budget:.12g}")
    logz = np.log(estimates[:, 0])+scale
    return logz, estimates[:, 1:]/estimates[:, :1], float(budget), status.neval


def check_positive(fc, ell, levels, options, candidates):
    logz, p, budget, nodes = positive(fc, ell, levels, options)
    a = np.asarray([candidates[k].log_normalizer for k in options])
    b = np.stack([np.exp(candidates[k].log_survival[:len(levels)]) for k in options])
    dz, dp = np.max(np.abs(a-logz)), np.max(np.abs(p-b))
    if max(dz, dp) > TOL:
        raise ArithmeticError(f"Independent positive comparison failed {dz:.12g}, {dp:.12g}")
    return dict(log_normalizer_error=dz, prediction_error=dp, integration_budget=budget, nodes=nodes)


def predict(fc, fitted, arm, part, total, peer_parts, peer_totals, *, verify=False):
    """Predict fixed ratios. The held sum sets the last CDF query only."""
    if not total > part > 0:
        raise ValueError("Require a complete two-part target")
    ell = np.log(part)
    levels = np.r_[ell+np.log(RATIOS), np.log(total)]
    options = laws(fitted, arm)
    analytic = continuous_laws(fc, ell, levels, options)
    controls = check_positive(fc, ell, levels[:3], options, analytic) if verify else {}
    rows = {k: (*continuous(v.log_survival), v.log_normalizer, v.largest_condition)
            for k, v in analytic.items()}
    p, details, logz, fallback = weighted(fc, total, part, peer_totals, peer_parts, analytic["uniform"])
    rows["weighted_ratios"] = p, details, logz, None
    rows["empirical"] = *discrete(total, part, peer_totals, peer_parts), None, None
    rows["point"] = *discrete(total, part, [1], [1]), None, None
    return rows, controls, fallback
