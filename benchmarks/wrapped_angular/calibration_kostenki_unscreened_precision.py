"""Auxiliary stratification and simultaneous ratio intervals at the fixed Kostenki site."""

from dataclasses import dataclass
from math import exp, expm1, log, log1p, sqrt

import numpy as np
from scipy.special import log_ndtr, ndtr, ndtri

from .calibration_kostenki_bounds import log_tail_means
from .calibration_marginal_ratio import correction, summarize, totals
from .calibration_receipts import require

PAIRS = 2**20
BLOCK = 4096
CELLS = 32
SEED = 14072243
SLOPES = (.01, .02, .04, .06, .08, .12, .16, .20, .26, .32)
CASES = (("plus", 1.35), ("plus", 1.4), ("minus", 1.4), ("single", 1.4))
LOSS = log(2*len(CASES)*len(SLOPES)/.05)
GUARD = 1.e-8
PROPOSAL_TV = 5.e-10


def cdf_guard(rate):
    """Worst inversion displacement if only the proposal's label probabilities changed."""
    require(0. < rate <= 1., "Bad proposal rate")
    slope = np.asarray(SLOPES)
    scale = np.max(slope/(slope-2.*correction(slope)))
    radius = float(PROPOSAL_TV*scale/rate)
    require(radius <= GUARD, "Cumulative probability sensitivity exceeds the decision margin")
    return radius


def stream(replicate, index):
    require(replicate in (0, 1) and index in (0, 1, 2), "Unregistered random stream")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, replicate, index])))


def stratify(uniforms):
    """One random point in each probability cell along the last axis."""
    x = np.asarray(uniforms, float)
    require(x.ndim >= 1 and x.size and ((x > 0.) & (x < 1.)).all(), "Invalid uniforms")
    n = x.shape[-1]
    j = np.arange(n, dtype=float)
    u = (x+j)/n
    require(np.all((j/n < u) & (u < (j+1.)/n)), "Probability rounded to a cell boundary")
    return u


def conditional(mean, variance, nu, uniforms):
    """Unbiased estimates of three conditional Jensen integrals and an exact single-bed CDF."""
    m = np.asarray(mean, float).reshape(-1, 1)
    require(np.isfinite(m).all() and np.isfinite([variance, nu]).all() and min(variance, nu) > 0.,
            "Invalid conditional common-field parameters")
    require(uniforms.shape == (len(m), CELLS), "Wrong number of auxiliary strata")
    u = stratify(uniforms)
    z = ndtri(u)
    h = np.stack((.5*nu*nu+log_ndtr(z-nu)-np.log(u), .5*nu*nu+log_ndtr(nu-z)-np.log1p(-u)))
    reference = np.stack(log_tail_means(nu, u.ravel())).reshape(h.shape)
    error = float(np.max(np.abs(h-reference)))
    require(error <= 1.e-9 and np.all(np.diff(h, axis=-1) >= -1.e-9),
            "Inconsistent auxiliary mean or monotonicity")
    value = np.empty((len(m), len(CASES)))
    for j, (name, threshold) in enumerate(CASES):
        offset = m-log(threshold)
        if name == "single":
            value[:, j] = ndtr(offset[:, 0]/sqrt(variance+nu**2))
        else:
            argument = (offset+h[int(name == "plus")])/sqrt(variance)
            value[:, j] = ndtr(argument).mean(axis=1)
    require(((0. <= value) & (value <= 1.)).all() and (value[:, 0] >= value[:, 1]).all()
            and (value[:, 1] >= value[:, 2]).all(), "Invalid conditional estimates")
    return value, error


def planning(pairs, rate, dispersion):
    """Conservative half-width for a given normalized paired dispersion and mean ratio."""
    require(pairs > 0 and 0. < rate <= 1. and dispersion >= 0., "Bad planning scenario")
    answer = []
    for slope in SLOPES:
        d = -log1p(-exp(2*slope)*(expm1(2*slope)-2*slope)/4)
        a = slope-2*d*sqrt(dispersion)
        y = d*dispersion+LOSS/(2*pairs*rate)
        det = a*a-4*d*y
        if a > 0. and det >= 0.:
            answer.append((2.*y/(a+sqrt(det)), slope))
    return min(answer, default=(1., None))


def grouped(ratios, values, block=BLOCK):
    require(ratios.ndim == 2 and ratios.shape[0] == 2 and block > 0 and ratios.shape[1] % block == 0
            and values.shape == (*ratios.shape, len(CASES)), "Unexpected paired sample size")
    return summarize(ratios, values, blocks=ratios.shape[1]//block)


@dataclass
class Limits:
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    dispersion: np.ndarray
    denominator: float
    max_error: float


def root_check(den, num, a, b, c):
    """Solve the scalar quadratic in the outward displacement, independent of bisection."""
    centre = min(1., max(0., num/den))
    d0 = max(0., a+centre*(c*centre-2*b))
    endpoints = []
    for direction in (-1., 1.):
        end = 0. if direction < 0. else 1.
        length = abs(end-centre)
        at_end = max(0., a+end*(c*end-2*b))
        best = length
        for slope in SLOPES:
            d = -log1p(-exp(2*slope)*(expm1(2*slope)-2*slope)/4)
            if slope*den*length <= LOSS+d*at_end:
                continue
            constant = LOSS+d*d0
            linear = slope*den-2*d*direction*(c*centre-b)
            discriminant = linear**2-4*d*c*constant
            require(discriminant >= 0. and linear > 0., "Invalid ratio quadratic")
            best = min(best, 2.*constant/(linear+sqrt(discriminant)))
        endpoints.append(centre+direction*best)
    return endpoints


def invert(parts):
    """Intersect both signed tests over ten slopes, retaining the outer endpoints."""
    den, num, a, b, c = totals(parts)
    require(num.shape == (len(CASES),), "Missing probability comparisons")
    if den == 0.:
        missing = np.full_like(num, np.nan)
        return Limits(missing, np.zeros_like(num), np.ones_like(num), missing.copy(), 0., 0.)
    centre = np.clip(num/den, 0., 1.)
    lambdas = np.array(SLOPES)[:, None]
    penalty = correction(lambdas)

    def delta(t):
        x = a+t*(c*t-2.*b)
        require(np.all(np.isfinite(x)) and np.all(x >= -1.e-10*(1.+den)), "Negative squared difference")
        return np.maximum(x, 0.)

    limits = []
    for direction in (-1., 1.):
        inner = np.broadcast_to(centre, (len(SLOPES), len(CASES)))
        outer = np.full_like(inner, 0. if direction < 0. else 1.)
        for _ in range(64):
            mid = .5*(inner+outer)
            accepted = direction*lambdas*(den*mid-num) <= LOSS+penalty*delta(mid)
            inner, outer = np.where(accepted, mid, inner), np.where(accepted, outer, mid)
        limits.append((np.max if direction < 0. else np.min)(outer, axis=0))
    lower, upper = limits
    roots = np.asarray([root_check(den, *v, c) for v in zip(num, a, b, strict=True)]).T
    err = float(np.max(np.abs(roots-np.array(limits))))
    require(err <= 1.e-10 and np.all((0. <= lower) & (lower <= centre)
                                     & (centre <= upper) & (upper <= 1.)), "Ratio inversion disagrees")
    return Limits(centre, lower, upper, delta(centre)/den, float(den), err)


def single_bound(p):
    """Propagate an upper bound at 1.4 cm to 1.35 with the same conditional law."""
    require(0. <= p <= 1., "Bad single-bed upper limit")
    return min(1., float(ndtr(ndtri(p)+sqrt(2.)*log(1.4/1.35)/.3))+GUARD)
