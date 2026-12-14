"""Finite Gaussian residual and fractional-allocation controls, with no survey outcomes."""

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri

from .enco_overlap import TOL, Weights, transfer, variation
from .enco_residual import LEVEL, compare, distance


def normal(z):
    return np.exp(-.5*z*z)/np.sqrt(2.*np.pi)


def residual_cdf(b, c, t, u, lower, upper, cut):
    """Integrate over the *coefficient*, with a conditional reading interval.

    In original coordinates beta has mean b and variance c, cov(beta,z)=t.
    The log density tilt is -u*beta. Given beta the reading law is unchanged.
    """
    if not 0. < t*t < c or not lower < upper:
        raise ValueError("Use a correlated positive definite Gaussian and a nonempty interval")
    v, sd = c-t*t, np.sqrt(c)
    residual_sd = np.sqrt(v/c)
    delta = u*np.sqrt(v)
    endpoints = [(t*z-cut*np.sqrt(v)+u*c)/sd for z in (lower, upper) if np.isfinite(z)]
    breaks = [-np.inf, *sorted(endpoints), np.inf]

    def integrand(x):
        beta = b-u*c+sd*x
        z = (cut*np.sqrt(v)+beta-b)/t
        a, h = (lower, min(upper, z)) if t > 0. else (max(lower, z), upper)
        if h <= a:
            return 0.
        centre = (beta-b)*t/c
        return normal(x)*(ndtr((h-centre)/residual_sd)-ndtr((a-centre)/residual_sd))

    result, err = 0., 0.
    for a, h in zip(breaks[:-1], breaks[1:], strict=True):
        total, error = quad(integrand, a, h, epsrel=1.e-12, epsabs=1.e-13)
        result += total
        err += error
    denom = ndtr(upper+u*t)-ndtr(lower+u*t)
    if denom <= 0.:
        raise ArithmeticError("Control requires resolved conditioning mass")
    cdf = ndtr(cut-delta)
    return dict(b=b, c=c, loading=t, tilt=u, lower=lower, upper=upper, cut=cut,
                predicted=cdf, integrated=result/denom, error=abs(cdf-result/denom),
                quadrature_allowance=err/denom)


def fractional(source, target, limit):
    """Exact fractional allocation by descending target/source ratio."""
    left, value = limit, 0.
    for i in np.argsort(-target/source, kind="stable"):
        take = min(left, source[i])
        value += target[i]*(take/source[i])
        left -= take
    return value


def point(p, q, d, r):
    """Calculate both sides on exact discrete masses and within-label normal shifts."""
    a, b = [Weights.from_logs(np.log(x), np.log(x)) for x in (p, q)]
    previous = variation(a, b, d, point=True)
    tv = distance(a, b, d, previous, point=True)
    old, _ = transfer(a, b, d, r, tv["state_upper"])
    out, sizes, dual = compare(a, b, d, r, tv["label_upper"], old["best"], point=True)
    exact = fractional(p, q, r)
    if abs(exact-out["label_upper"]) > TOL:
        raise ArithmeticError("Manufactured fractional allocation failed")
    return dict(**out, label_exact=exact, variation=tv["state_lower"]), sizes, dual


def controls():
    rows = [residual_cdf(.45, .8**2, t, u, low, .4, x)
            for t in (-.55, .55) for u in (0., 1.3)
            for low in (-np.inf, -.7) for x in (-1., 0., 1., 2.)]
    if any(not max(row["error"], row["quadrature_allowance"]) < 1.e-10 for row in rows):
        raise ArithmeticError("Gaussian residual control failed")
    trials = (
        ("shift", [1.], [1.], [1.], .01),
        ("ties", [.2, .3, .5], [.4, .1, .5], [0., 0., 0.], .37),
        ("mixed", [.4, .2, .4], [.4, .5, .1], [0., .6, .8], .375),
        ("zero", [1.], [1.], [1.], 0.),
        ("one", [1.], [1.], [1.], 1.),
        ("tail", [1.], [1.], [.5], 1.e-250),
        ("small_size", [.5, .5], [.85, .15], [.5, .001], .01),
    )
    cases, choices, prices = [], [], []
    for name, p, q, d, r in trials:
        out, sizes, dual = point(np.array(p), np.array(q), np.array(d), r)
        if name == "shift":
            # Two independent N(0,1) coordinates. Shift X only, preserving
            # the probability for a fixed threshold on exp(Y).
            x_event = ndtr(ndtri(r)+1.)
            y_event = ndtr(ndtri(r))
            if (abs(out["attainable"]-x_event) > TOL or not y_event+TOL < LEVEL < x_event-TOL):
                raise ArithmeticError("The event distinction failed")
            out.update(x_event=x_event, y_event=y_event, y_threshold=np.exp(-ndtri(r)))
        if name == "ties" and not any(row["ties"] > 0 for row in sizes):
            raise ArithmeticError("Missing a zero-shift tie")
        if name == "tail" and abs(out["log_attainable"]-np.log(ndtr(ndtri(r)+.5))) > 1.e-7:
            raise ArithmeticError("Remote normal probability failed")
        if name == "small_size" and not any(row["tiny_source"] for row in sizes):
            raise ArithmeticError("Missing a log-space underflow control")
        cases.append(dict(example=name, **out))
        choices.extend(dict(example=name, **row) for row in sizes)
        prices.extend(dict(example=name, **row) for row in dual)
    return dict(conditional=rows, controls=cases, control_sizes=choices, control_prices=prices)
