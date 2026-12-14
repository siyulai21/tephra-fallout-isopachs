"""Positive quadratures and limiting cases for the censored Gaussian comparison."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr, roots_laguerre, roots_legendre

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular import geometry as geo
from .enco_convex import (
    LOG_TOL, TOL, coefficient_box, component_bounds, distribution, innovation_mean, original_weights,
)
from .enco_envelope import Mesh
from .enco_huilo import original_transport, pair_brackets
from .enco_moments import ORDERS


def standard(rho):
    return np.array([[1., 0.], [rho, np.sqrt(1.-rho*rho)]])


def call(mean, sd, strike):
    z = (mean-np.log(strike))/sd
    return np.exp(mean+.5*sd**2)*ndtr(z+sd)-strike*ndtr(z)


def matched():
    """Symmetric truncation gives the same mean and opposite survival comparisons."""
    rows = []
    a = 1.
    mass = ndtr(a)-ndtr(-a)
    x, w = roots_legendre(32)
    for z in (-1.5, -.5, 0., .5, 1.5):
        t = np.exp(z)
        cut = np.clip(z, -a, a)
        loc = cut+.5*(a-cut)*(1.+x)
        area = w@((np.exp(loc)-t)*np.exp(-.5*loc**2))*(a-cut)/(2.*np.sqrt(2.*np.pi)*mass)
        survival = (ndtr(a)-ndtr(cut))/mass
        comparison = call(0., 1., t)
        if area > comparison+1.e-13:
            raise ArithmeticError("Matched-centre call comparison failed")
        rows.append(dict(log_threshold=z, conditional_survival=survival, gaussian_survival=ndtr(-z),
                         conditional_call=area, gaussian_call=comparison))
    return rows


def rare_quadrature(t, rho, n):
    """Rescale both orthant tails below −t before applying positive Laguerre weights."""
    x, w = roots_laguerre(n)
    h = (1.+rho)/t
    # Y = −t−h u for both coordinates. Factoring the constant and linear
    # exponent leaves a bounded additional factor on the positive quadrant.
    penalty = h*h*(x[:, None]**2+x[None, :]**2-2.*rho*np.outer(x, x))/(2.*(1.-rho*rho))
    a = np.outer(w, w)*np.exp(-penalty)
    value = -t-h*(x@a.sum(axis=1))/a.sum()
    first = 2.*np.log(h)-np.log(2.*np.pi)-.5*np.log1p(-rho*rho)-t*t/(1.+rho)
    return first+np.log(a.sum()), value


def rare():
    rows = []
    for rho in (-.5, 0., .5):
        for t in (8., 20., 40.):
            m = np.zeros((1, 2))
            H, lo, hi = standard(rho), np.full(2, -np.inf), np.full(2, -t)
            low, high = pair_brackets(m, H, lo, hi)[0, 2:]
            logp, value = rare_quadrature(t, rho, 128)
            previous = rare_quadrature(t, rho, 64)
            error = np.max(np.abs(np.subtract(previous, [logp, value])))
            shift = innovation_mean(m, H, lo, hi, np.array([[low, high]]))
            direct = innovation_mean(m, H, lo, hi, np.full((1, 2), logp))
            v = np.linalg.solve(H, np.full(2, value))
            gradient_error = np.max(np.abs(v-direct.lower[0]))
            gap = max((shift.lower[0]-v).max(), (v-shift.upper[0]).max())
            if (not low-LOG_TOL <= logp <= high+LOG_TOL or max(error, gradient_error, gap) > LOG_TOL
                    or direct.fallback[0] or shift.fallback[0]):
                raise ArithmeticError("Orthant control failed")
            rows.append(dict(rho=rho, distance_sd=t, log_lower=low, log_probability=logp, log_upper=high,
                             log_gap=high-low, conditional_mean=value, leading_mean=-t-(1.+rho)/t,
                             asymptotic_ratio=(-value-t)*t/(1.+rho),
                             mean_z1_low=shift.lower[0, 0], mean_z1_high=shift.upper[0, 0],
                             quadrature_error=error, gradient_error=gradient_error,
                             mean_gap=(shift.upper-shift.lower).max()))
    return rows


def tensor(m, H, lo, hi, n):
    """Gaussian density over an ordinary finite rectangle, with no CDF transform."""
    x, w = roots_legendre(n)
    y = lo+.5*(hi-lo)*(1.+x[:, None])
    grid = np.stack(np.meshgrid(*y.T), axis=-1).reshape(-1, 2)
    z = np.linalg.solve(H, (grid-m).T).T
    log_weight = np.log(np.outer(w, w).ravel())-.5*np.sum(z*z, axis=1)
    log_weight += np.log(np.prod(hi-lo)/(8.*np.pi*np.linalg.det(H)))
    logp = logsumexp(log_weight)
    return logp, z, np.exp(log_weight-logp)


def finite_example(rho, n):
    """Two readings, two regions and one positive random multiplier shared by both."""
    m = np.array([.23, -.18])
    H = np.diag([.85, 1.1])@standard(rho)
    lo, hi = np.array([-.75, -1.2]), np.array([1.3, .3])
    logp, z, density = tensor(m, H, lo, hi, n)
    r = density@z
    shift = innovation_mean(m[None], H, lo, hi, np.full((1, 2), logp))
    if shift.fallback[0] or np.max(np.abs(r-shift.lower[0])) > LOG_TOL:
        raise ArithmeticError("Independent rectangle gradient failed")
    # X = b+Dᵀ Z+tau*W 1 before conditioning. W is standard normal and
    # independent of Z. For each quadrature point the integral is lognormal.
    tau = .41
    b = np.array([.23, -.38])
    D = np.array([[.52, -.25], [.18, .36]])
    C = D.T@D+tau*tau*np.ones((2, 2))
    volumes = np.array([.8, 1.7])
    t = np.array([1., 2., 5., 12., 50.])
    true = b+z@D
    logvol = np.log(np.exp(true)@volumes)
    centre, half = coefficient_box(b[None], D, shift)
    mean = density@true
    mean_error = np.max(np.abs(mean-centre[0]))
    np.testing.assert_allclose(centre[0], mean, atol=LOG_TOL, rtol=0.)
    # Population comparison calls and simultaneous moment orders.
    sd = np.sqrt(np.diag(C))
    log_first, upper_sd = distribution(np.log(volumes[:, None]), np.eye(2), np.zeros((2, 2)),
                                         centre, half, C)
    levels = component_bounds(log_first, upper_sd, t)
    rows = []
    for k in ORDERS:
        actual = (density@np.exp(k*logvol+.5*(k*tau)**2))**(1./k)
        upper = volumes@np.exp(mean+.5*k*sd**2)
        if actual > upper+TOL:
            raise ArithmeticError("Conditional moment outside convex order")
        rows.append(dict(rho=rho, target="norm", x=k, actual=actual, upper=upper,
                         log_probability=logp, mean_error=mean_error))
    for j, value in enumerate(t):
        actual = density@ndtr((logvol-np.log(value))/tau)
        upper = np.exp(levels["combined25"][0, j])
        if actual > upper+TOL:
            raise ArithmeticError("Whole-volume survival exceeds conditional ceiling")
        rows.append(dict(rho=rho, target="volume", x=value, actual=actual, upper=upper,
                         log_probability=logp, mean_error=mean_error))
        for a in range(2):
            actual = density@call(true[:, a], tau, value)
            upper = call(mean[a], sd[a], value)
            if actual > upper+TOL:
                raise ArithmeticError("Conditional call outside convex order")
            rows.append(dict(rho=rho, target=f"call-{a}", x=value, actual=actual, upper=upper,
                             log_probability=logp, mean_error=mean_error))
    return rows


def finite():
    rows = []
    for rho in (-.7, 0., .7):
        for a, b in zip(finite_example(rho, 40), finite_example(rho, 80), strict=True):
            error = max(abs(a[k]-b[k]) for k in ("actual", "upper", "log_probability"))
            if error > TOL:
                raise ArithmeticError("Independent product quadrature unresolved")
            rows.append(dict(**b, quadrature_error=error))
    return rows


def geometry():
    """Check the shift and weights by direct 2×2 Gauss integration on each fine cell."""
    edges = np.array([0., 1.5, 4.5, 120., EarthDomain.wgs84(-32.).rho_max])
    bearings, steps = 4, 4
    law = geo.Continuation(geo.CROSSWIND_POLAR, 4.5, tuple(np.linspace(0., 1., 16)))
    grid = Mesh(edges, bearings, None, None, None, None, None)
    # Include one example from each dilution branch and extremes of eccentricity.
    labels = np.array([0, 89, 294, 430, 587, 631, 881])
    a, b = np.linspace(edges[:-1], edges[1:], steps+1, axis=1)[:, :-1], np.diff(edges)/steps
    n = bearings*steps
    low = np.repeat(a.ravel(), n)
    high = low+np.repeat(b, n*steps)
    theta = np.tile(2.*np.pi*(np.arange(n)+.5)/n, len(a)*steps)
    sub = Mesh(None, n, low, high, theta, np.pi/n, np.pi*(high**2-low**2)/n)
    parent = np.repeat(np.arange(len(a)), n*steps)
    angle = np.tile(np.repeat(np.arange(bearings), steps), len(a)*steps)
    tests = []
    for scale in (3., 192.):
        result, error = original_weights(grid, scale, law, steps)
        estimate = np.full((len(edges), bearings, len(labels)), -np.inf)
        ceiling = original_transport(sub, scale, law)[:, labels]
        excess = -np.inf
        for i in (-1., 1., -1./np.sqrt(3.), 1./np.sqrt(3.)):
            for j in (-1., 1., -1./np.sqrt(3.), 1./np.sqrt(3.)):
                r = .5*((1.-i)*low+(1.+i)*high)
                phi = theta+sub.half*j
                xy = np.column_stack((r*np.sin(phi), r*np.cos(phi)))
                actual = geo.transported_mean(xy, 1., scale, law)[labels].T
                excess = max(excess, np.max(actual-ceiling))
                if abs(i) == 1. or abs(j) == 1.:
                    continue
                u = (r-edges[parent])/(edges[parent+1]-edges[parent])
                v = phi*bearings/(2.*np.pi)-angle
                jacobian = .5*(high-low)*sub.half*r*1.e-5
                for h, radial in enumerate((1.-u, u)):
                    for k, azimuth in enumerate((1.-v, v)):
                        contrib = np.log(jacobian*radial*azimuth)[:, None]+ceiling
                        np.logaddexp.at(estimate, (parent+h, (angle+k) % bearings), contrib)
        discrepancy = np.max(np.abs(result[:, labels]-estimate.reshape(-1, len(labels))))
        if max(discrepancy, excess, error) > TOL:
            raise ArithmeticError("Original transport weights or seam endpoint failed")
        tests.append(dict(scale_km=scale, discrepancy=discrepancy, kernel_excess=excess, total_error=error))
    return tests


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for task in (matched, rare, finite, geometry):
        rows = task()
        pd.DataFrame(rows).to_csv(args.output/(task.__name__+".csv"), index=False, float_format="%.15g")
        print(task.__name__, len(rows), flush=True)


if __name__ == "__main__":
    main()
