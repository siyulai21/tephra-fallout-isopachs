"""Continuous envelopes for averaging heterogeneous section locations in a disk."""

from math import erfc, exp, isfinite, log, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr

from . import calibration_kostenki_bounds as b
from .calibration_receipts import require


def probability(x, sd, L, H, *, upper):
    """Integrate over the nominal Gaussian. All arguments use broadcastable shapes."""
    denominator = np.where((x < 0.) == upper, sd+H, sd-L)
    return ndtr(x/denominator)


def adaptive(m, s, nu, t, D, d2, L, H, *, upper):
    """Independent normal-scale integral using max/min of two ordinary Gaussian CDFs."""
    require(0. <= H <= L <= sqrt(d2) < s and nu > 0. and D >= 0., "Invalid control parameters")
    offset = m-b.tick(t)+(D if upper else -D-.5*d2)
    v = sqrt(nu**2+d2)
    choose = max if upper else min

    def normal(y):
        return .5*erfc(-y/sqrt(2.))

    def x(y):
        ratio = normal(v-y)/normal(-y) if upper else normal(y-v)/normal(y)
        return offset+.5*v**2+log(ratio)

    def integrand(y):
        r = x(y)
        return choose(normal(r/(s+H)), normal(r/(s-L)))*exp(-y*y/2.)/sqrt(2.*pi)

    points = list(range(-9, 10))
    if x(-10.) < 0. < x(10.):
        points.append(brentq(x, -10., 10.))
    value, error = quad(integrand, -10., 10., points=points, epsabs=2.e-12, epsrel=2.e-12, limit=200)
    require(isfinite(error) and error < b.TOL, "Adaptive integral not resolved")
    return b.probability(value), error


def sums(law, limits, t, n):
    require(type(n) is int and n >= 2, "Invalid quadrature grid")
    D, d2, L, H = (limits[k] for k in ("D", "d2", "L", "H"))
    require(all(v.shape == law.mean.shape and np.isfinite(v).all() for v in (D, d2, L, H))
            and np.all(D >= 0.) and np.all(d2 >= 0.) and np.all(np.sqrt(d2) < law.sd)
            and np.all((0. <= H) & (H <= L) & (L <= np.sqrt(d2))), "Unsupported slope limits")
    v = np.sqrt(law.independent_variance+d2)
    u = np.arange(1, n)/n
    offsets = (law.mean-b.tick(t)-D-.5*d2, law.mean-b.tick(t)+D)
    endpoint = [probability(offset+.5*v*v, law.sd, L, H, upper=k == 1)
                for k, offset in enumerate(offsets)]
    total = np.empty((2, len(v)))
    for scale in np.unique(v):
        ix = np.flatnonzero(v == scale)
        for k, h in enumerate(b.log_tail_means(scale, u)):
            require(np.all(np.diff(h) >= -b.TOL), "Conditional mean grid is not ordered")
            for start in range(0, len(ix), 64):
                rows = ix[start:start+64]
                x = offsets[k][rows, None]+h
                y = probability(x, law.sd[rows, None], L[rows, None], H[rows, None], upper=k == 1)
                total[k, rows] = np.sum(y, axis=1)
    a, c = total
    low, high = endpoint
    components = dict(minus_left=a/n, minus_right=(a+low)/n,
                      plus_left=(c+high)/n, plus_right=(c+1.)/n)
    require(np.all(components["minus_right"] <= low+b.TOL)
            and np.all(low <= high+b.TOL) and np.all(high <= components["plus_left"]+b.TOL),
            "Endpoint order failed")
    widths = (low/n, (1.-high)/n)
    for key, width in zip(("minus", "plus"), widths, strict=True):
        require(np.max(np.abs(components[key+"_right"]-components[key+"_left"]-width)) <= b.TOL,
                "Grid width differs from telescoping endpoints")
    bounds = {k: law.average(x) for k, x in components.items()}
    widths = {"expected_"+k+"_width": law.average(w)
              for k, w in zip(("minus", "plus"), widths, strict=True)}
    for name in ("minus", "plus"):
        require(abs(bounds[name+"_right"]-bounds[name+"_left"]-widths["expected_"+name+"_width"])
                <= b.TOL, "Mixture grid width changed")
    return components, bounds, widths


def overlaps(bounds):
    for sign in ("minus", "plus"):
        a, c = b.widened(bounds[sign+"_left"], bounds[sign+"_right"])
        if any(a <= cut <= c for cut in b.CUTS):
            return True
    return False


def classify(low, high):
    require(b.probability(low) <= b.probability(high), "Reversed probability limits")
    if high < b.CUTS[0]:
        return "high"
    if low > b.CUTS[1]:
        return "low"
    if low > b.CUTS[0] and high < b.CUTS[1]:
        return "covered"
    return "unresolved"


def evaluate(law, limits, size, t, indices):
    previous = None
    history, checks = [], []
    for n in b.STEPS:
        cells, bounds, widths = sums(law, limits, t, n)
        if previous is not None:
            b.check_nested(previous, cells)
        history.append(dict(radius_m=size, thickness_cm=t, cells=n, **bounds, **widths))
        if n == b.STEPS[1] and not overlaps(bounds):
            break
        previous = cells
    for i in indices:
        parameters = {k: limits[k][i] for k in ("D", "d2", "L", "H")}
        for sign in ("minus", "plus"):
            value, error = adaptive(law.mean[i], law.sd[i], law.nu[i], t, **parameters, upper=sign == "plus")
            lo, hi = cells[sign+"_left"][i], cells[sign+"_right"][i]
            require(lo-b.TOL <= value <= hi+b.TOL, "Adaptive integral outside uniform bounds")
            checks.append(dict(radius_m=size, thickness_cm=t, packet_index=i, sign=sign,
                               left=lo, right=hi, normal_integral=value, quad_error=error))
    lo, hi = b.widened(bounds["minus_left"], bounds["plus_right"])
    row = dict(**history[-1], minimum_survival=lo, maximum_survival=hi, status=classify(lo, hi))
    return row, history, checks


def check_growth(inner, outer):
    """For nested spatial disks, lower decreases and upper increases."""
    require(inner["minus_right"]+b.TOL >= outer["minus_left"]
            and inner["plus_left"] <= outer["plus_right"]+b.TOL, "Envelope contracted on larger disk")
    if inner["cells"] == outer["cells"]:
        for side in ("left", "right"):
            require(inner["minus_"+side]+b.TOL >= outer["minus_"+side]
                    and inner["plus_"+side] <= outer["plus_"+side]+b.TOL,
                    "Same-resolution envelope contracted on larger disk")


def one_bed(law, vectors, t):
    variance = vectors["diagonal"]+law.independent_variance[:, None]
    require(np.all(variance > 0.), "Nonpositive marginal variances")
    return law.weight @ ndtr((vectors["direct_mean"]-b.tick(t))/np.sqrt(variance))
