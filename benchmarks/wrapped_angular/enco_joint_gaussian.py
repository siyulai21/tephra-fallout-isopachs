"""Gaussian rectangle probabilities with one cross-block integration.

The analytical remainder applies to exact Gaussian arithmetic. CDFs are
widened separately at every signed term. See enco-joint/design.md.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb

import numpy as np
from scipy.special import ndtr, owens_t, roots_legendre

ORDERS = (2, 4, 6, 8, 12, 16, 24)
CDF_ERROR = 1.e-9
RHO_ERROR = 1.e-10
GOAL = 4.e-6


@dataclass(frozen=True)
class Limits:
    low: np.ndarray
    high: np.ndarray

    def verify(self):
        if not (np.isfinite(self.low).all() and np.isfinite(self.high).all()
                and np.all((0. <= self.low) & (self.low <= self.high) & (self.high <= 1.))):
            raise ArithmeticError("Empty or invalid probability interval")
        return self

    def intersect(self, other):
        return Limits(np.maximum(self.low, other.low), np.minimum(self.high, other.high)).verify()

    def variance(self):
        centre = np.maximum(self.low, np.minimum(.5, self.high))
        return centre*(1.-centre)

    def widen(self):
        return Limits(np.maximum(0., self.low-CDF_ERROR), np.minimum(1., self.high+CDF_ERROR)).verify()


def bivariate(x, y, correlation):
    """Standard bivariate lower CDF, with axis, singular and infinite limits."""
    x, y, rho = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float),
                                     np.asarray(correlation, dtype=float))
    if not ((np.abs(rho) <= 1.).all() and not np.isnan(x).any() and not np.isnan(y).any()):
        raise ValueError("Invalid bivariate Gaussian evaluation")
    a, b = ndtr(x), ndtr(y)
    exceptional = (x == 0.) | (y == 0.) | (np.abs(rho) == 1.) | ~np.isfinite(x) | ~np.isfinite(y)
    s = np.sqrt((1.-rho)*(1.+rho))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # Subtract the nearer of +1 or -1 first, avoiding cancellation
        # between nearly equal ratios and correlations close to unity.
        sign = np.copysign(1., rho)
        r = sign-rho
        first = ((y-sign*x)/x+r)/s
        second = ((x-sign*y)/y+r)/s
        value = .5*(a+b)-owens_t(x, first)-owens_t(y, second)-.5*((x < 0.) != (y < 0.))
    if exceptional.any():
        finite = np.isfinite(x) & np.isfinite(y)
        both = (x == 0.) & (y == 0.)
        axis = ((x == 0.) | (y == 0.)) & ~both & finite & (s > 0.)
        if axis.any():
            v = x[axis]+y[axis]
            value = np.array(value, copy=True)
            value[axis] = .5*ndtr(v)+owens_t(v, rho[axis]/s[axis])
        value = np.where(both, .25+np.arcsin(rho)/(2.*np.pi), value)
        value = np.where((rho == 1.) | ~finite, np.minimum(a, b), value)
        value = np.where(rho == -1., np.maximum(0., a+b-1.), value)
    if not (np.isfinite(value).all() and (value >= np.maximum(0., a+b-1.)-CDF_ERROR).all()
            and (value <= np.minimum(a, b)+CDF_ERROR).all()):
        raise ArithmeticError("Impossible bivariate CDF")
    return value


def cdf(x, y=None, rho=None):
    value = ndtr(x) if y is None else bivariate(x, y, rho)
    return Limits(value, value).widen()


def difference(upper, lower):
    return Limits(np.maximum(0., upper.low-lower.high), np.minimum(1., upper.high-lower.low)).verify()


def strip(x, low, high, rho):
    """Probability of X≤x, low<Y≤high, or just low<Y≤high if x is absent."""
    def end(z):
        return cdf(z) if x is None else cdf(x, z, rho)

    right = end(high)
    if np.isneginf(low).all():
        return right
    # An infinite negative endpoint is a structural zero.
    left = end(low)
    left = Limits(left.low, np.where(np.isneginf(low), 0., left.high))
    return difference(right, left)


def event_box(low, high, rho):
    """Two reading events, respecting the signs of all finite endpoints."""
    low, high = np.broadcast_arrays(low, high)
    if low.shape[-1] != 2 or not (low < high).all():
        raise ValueError("Expected two positive-width event intervals")
    if np.isneginf(low[..., 1]).all():
        return strip(high[..., 1], low[..., 0], high[..., 0], rho)
    right = strip(high[..., 0], low[..., 1], high[..., 1], rho)
    if np.isneginf(low[..., 0]).all():
        return right
    left = strip(low[..., 0], low[..., 1], high[..., 1], rho)
    return difference(right, Limits(left.low, np.where(np.isneginf(low[..., 0]), 0., left.high)))


def frechet(a, b):
    return Limits(np.maximum(0., a.low+b.low-1.), np.minimum(a.high, b.high)).verify()


@lru_cache(maxsize=None)
def defects(order):
    """Exact monomial integration errors 1-k*m_(k-1), including the zero prefix."""
    if order not in ORDERS:
        raise ValueError("Unregistered order")
    p = [(-1)**(order-j)*comb(order, j)*comb(order+j, j) for j in range(order+1)]
    m = [Fraction(1, j+1) for j in range(order)]
    for j in range(order, 16*order):
        m.append(-sum(p[h]*m[j-order+h] for h in range(order))/p[-1])
    d = [Fraction(1, 1)-k*x for k, x in enumerate(m, 1)]
    if any(d[:2*order]) or any(not 0 < x <= 1 for x in d[2*order:]):
        raise ArithmeticError("Impossible monomial remainder")
    return tuple(d)


@lru_cache(maxsize=None)
def multipliers(order):
    d = defects(order)
    powers = np.arange(2*order+1, len(d)+2, dtype=int)
    values = np.array([*map(float, d[2*order:]), 1.])
    return powers, np.minimum(1., np.nextafter(values, np.inf))


def factor(order, rho):
    if not 0. <= rho < 1.:
        raise ValueError("Singular pair of Gaussian blocks")
    r = min(1., rho+RHO_ERROR)
    powers, values = multipliers(order)
    return float(np.max(values*np.power(r, powers)))


@lru_cache(maxsize=None)
def nodes(order):
    t, weight = roots_legendre(order)
    return .5*(1.+t), .5*weight


@dataclass(frozen=True)
class Rule:
    rho: float
    order: int
    remainder: float
    goal_met: bool


def select(a, b, c, evidence):
    """First registered order whose uniform analytical remainder attains the target."""
    a, b, c = (np.asarray(x, float) for x in (a, b, c))
    if (not 0. < evidence <= 1. or a.shape not in ((1, 1), (2, 2))
            or b.shape != (2, 2) or c.shape != (len(a), len(b))):
        raise ValueError("Need one or two probes and two readings")
    full = np.block([[a, c], [c.T, b]])
    if (not np.isfinite(full).all() or not np.allclose(full, full.T, atol=1.e-12, rtol=0.)
            or not np.allclose(np.diag(full), 1., atol=1.e-12, rtol=0.)):
        raise ValueError("Expected a standardized Gaussian correlation block")
    np.linalg.cholesky(full)
    scaled = np.linalg.solve(np.linalg.cholesky(a), c)
    whitened = np.linalg.solve(np.linalg.cholesky(b), scaled.T).T
    rho = float(np.linalg.svd(whitened, compute_uv=False)[0])
    for order in ORDERS:
        limit = factor(order, rho)
        if .25*limit <= GOAL*evidence:
            return Rule(rho, order, limit, True)
    return Rule(rho, order, limit, False)


def evaluate(a, b, c, x, low, high, evidence, event=None, *, coincident=False):
    """Compute upper-probe and bounded-report intersections by Plackett's identity.

    x has shape (..., p) and low/high have broadcastable shape (..., 2).
    Cross covariances are scaled by t. All remaining coordinates condition
    on the two boundary variables for the selected derivative term.
    """
    a, b, c, x, low, high = (np.asarray(v, float) for v in (a, b, c, x, low, high))
    if coincident:
        if (a.shape != (2, 2) or c.shape != (2, 2) or x.shape[-1] != 2
                or not np.allclose(a, 1., atol=1.e-12, rtol=0.)
                or not np.allclose(c[0], c[1], atol=1.e-12, rtol=0.)):
            raise ValueError("Inconsistent same-field duplicate pair")
        # A smaller upper cutoff on the negated probe means a larger
        # required thickness. This branch never applies to H.
        a, c, x = a[:1, :1], c[:1], np.min(x, axis=-1, keepdims=True)
    rule = select(a, b, c, evidence)
    if (x.shape[-1] != len(a) or not np.isfinite(x).all() or low.shape[-1] != 2
            or low.shape != high.shape or not (low < high).all()):
        raise ValueError("Incompatible standardized rectangle")
    p = cdf(x[..., 0]) if len(a) == 1 else cdf(x[..., 0], x[..., 1], a[0, 1])
    q = event_box(low, high, b[0, 1]) if event is None else event.verify()
    lower, upper = p.low*q.low, p.high*q.high
    t, wt = nodes(rule.order)
    # The p×2 cross-block entries are the only changing correlations.
    for i in range(len(a)):
        u = x[..., i, None]
        for j in range(2):
            if c[i, j] == 0.:
                continue
            k = 1-j
            r = c[i, j]*t
            det = (1.-r)*(1.+r)
            mult = wt*c[i, j]/(2.*np.pi*np.sqrt(det))
            # Regress the other Y on the two boundary variables (X_i,Y_j).
            y_a, y_b = c[i, k]*t, b[k, j]
            my1, my2 = (y_a-r*y_b)/det, (y_b-r*y_a)/det
            vy = 1.-my1*y_a-my2*y_b
            if not (vy > 0.).all():
                raise ArithmeticError("Nonpositive conditional reading variance")
            sy = np.sqrt(vy)
            if len(a) == 2:
                h = 1-i
                x_a, x_b = a[i, h], c[h, j]*t
                mx1, mx2 = (x_a-r*x_b)/det, (x_b-r*x_a)/det
                vx = 1.-mx1*x_a-mx2*x_b
                if not (vx > 0.).all():
                    raise ArithmeticError("Nonpositive conditional forecast variance")
                sx = np.sqrt(vx)
                corr = (c[h, k]*t-mx1*y_a-mx2*y_b)/(sx*sy)
                if not (np.abs(corr) < 1.).all():
                    raise ArithmeticError("Singular remaining pair")
            else:
                corr = None
            for sign, endpoints in ((1., high), (-1., low)):
                v = endpoints[..., j, None]
                if not np.isfinite(v).any():
                    continue
                # An infinite endpoint contributes exactly zero. Use a
                # finite dummy in its conditional calculation to avoid 0*∞.
                active = np.isfinite(v)
                v = np.where(active, v, 0.)
                weight = np.where(active, sign*mult*np.exp(-.5*(u*u+(v-r*u)**2/det)), 0.)
                shift = my1*u+my2*v
                left = (low[..., k, None]-shift)/sy
                right = (high[..., k, None]-shift)/sy
                coord = None if len(a) == 1 else (x[..., h, None]-mx1*u-mx2*v)/sx
                rect = strip(coord, left, right, corr)
                up = weight >= 0.
                lower = lower+np.sum(weight*np.where(up, rect.low, rect.high), axis=-1)
                upper = upper+np.sum(weight*np.where(up, rect.high, rect.low), axis=-1)
    error = rule.remainder*np.sqrt(p.variance()*q.variance())
    raw = Limits(lower-error-CDF_ERROR, upper+error+CDF_ERROR)
    result = raw.intersect(frechet(p, q))
    return result, rule, float(np.max(error))
