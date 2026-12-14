"""Manufactured controls for the original versus normalized probability audit."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import erf, logsumexp, ndtr, ndtri, roots_legendre

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular import geometry as geo
from .enco_convex import distribution
from .enco_envelope import mesh
from .enco_interpolation import vertices, weights
from .enco_overlap import TOL, Weights, derivative_bracket, extremum, transfer, variation


def density(x):
    return np.exp(-.5*x*x)/np.sqrt(2.*np.pi)


def close(x, y, tol=TOL):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0., equal_nan=False)


def weighted():
    """Integrate the positive part of the difference between two densities directly."""
    masses = ((.5, .5), (.7, .2), (.2, .7), (0., .9), (.4, 0.), (0., 0.),
              (.5, np.nextafter(.5, 1.)), (1.e-180, 1.e-280))
    for a, b in masses:
        for d in (0., 1.e-14, 1.e-6, .4, 2., 10.):
            with np.errstate(divide="ignore"):
                log_a, log_b = np.log([[a], [b]])
            r = extremum(log_a, log_b, [d])
            split = [0., d]
            if d > 0. and min(a, b) > 0.:
                split.append(.5*d+np.log(a/b)/d)
            direct, error = quad(lambda t: max(0., b*density(t-d)-a*density(t)),
                                 -12., 12.+d, points=split, epsabs=1.e-13, epsrel=1.e-13)
            lo, hi = derivative_bracket(log_a, log_b, [d], 128)
            if (r.low > direct+TOL or direct > r.high+TOL or r.low > hi+TOL
                    or r.high < lo-TOL or r.width > TOL or error > TOL):
                raise ArithmeticError("Weighted probability comparison failed")
            if a == b:
                close(r.high, b*erf(d/np.sqrt(8.)))
            yield dict(a=a, b=b, displacement=d, direct=direct, quadrature_error=error,
                       derivative_low=lo, derivative_high=hi, **asdict(r))


def tilt(rho, threshold, s):
    """Gaussian readings Y=rho X + noise, conditioned on Y ≤ threshold."""
    sigma = np.sqrt(1.-rho*rho)
    u = threshold-rho*s
    mass = ndtr(u)
    ratio = density(u)/mass
    mean, variance = s-rho*ratio, 1.-rho*rho*ratio*(ratio+u)

    def integrate(shift, low, power):
        def integrand(x):
            return (x-mean)**power*density(x-shift)*ndtr((threshold-rho*x)/sigma)

        value, error = quad(integrand, low, np.inf, epsabs=1.e-13, epsrel=1.e-13)
        if error/ndtr(threshold-rho*shift) > TOL:
            raise ArithmeticError("Large one-dimensional quadrature error")
        return value/ndtr(threshold-rho*shift)

    mass_check, first, second = [integrate(s, -np.inf, k) for k in range(3)]
    close([mass_check, first, second], [1., 0., variance])
    p = integrate(s, .5, 0)
    dp = integrate(s, .5, 1)
    step = 2.e-5
    numerical = (integrate(s+step, .5, 0)-integrate(s-step, .5, 0))/(2.*step)
    close(numerical, dp)
    slope = dp/density(ndtri(p))
    start = integrate(0., .5, 0)
    upper = ndtr(ndtri(start)+s)
    if abs(slope) > 1.+TOL or p > upper+TOL or variance > 1.+TOL:
        raise ArithmeticError("Conditional probability change exceeds the comparison curve")
    if rho == 0.:
        close([p, slope], [upper, 1.])
    return dict(correlation=rho, upper_reading=threshold, shift=s, prob_event=mass,
                mean=mean, variance=variance, p0=start, prob_above_half=p, transfer=upper,
                derivative=dp, finite_difference=numerical, probit_slope=slope)


def disconnected():
    """A nonconvex observation can violate the derivative and finite-shift bounds."""
    shift = .25
    x, y = ndtr(shift-3.), ndtr(-shift-3.)
    slope = density(3.)/(2.*ndtr(-3.))
    if x/(x+y) <= ndtr(shift) or slope <= density(0.):
        raise ArithmeticError("Nonconvex counterexample was lost")
    return dict(shift=shift, p0=.5, direct=x/(x+y), would_be_upper=ndtr(shift),
                derivative_at_zero=slope, would_be_derivative=density(0.))


def curves():
    """Sharp Gaussian shift, probability at a jump, and labelled versus marginal TV."""
    w = Weights.from_logs([0.], [0.])
    for d in (0., 1.e-14, .5, 2.):
        tv = variation(w, w, [d], point=True)
        for r in (0., 1.e-8, .1, .8, 1.):
            result, _ = transfer(w, w, [d], r, tv["state_high"])
            truth = ndtr(ndtri(r)+d)
            close(result["best"], truth)
            yield dict(case="single", shift=d, label_tv=tv["label_high"], state_tv=tv["state_high"],
                       marginal_tv=erf(d/np.sqrt(8.)), truth=truth, **result)

    # Both labels induce exactly the same standard normal in both models.
    # A state event can still select only the second label, and if needed
    # split either label at a normal quantile to attain the linear envelope.
    x = np.log([.8, .2])
    p = Weights.from_logs(x, x)
    q = Weights.from_logs(x[::-1], x[::-1])
    tv = variation(p, q, [0., 0.], point=True)
    close([tv["label_low"], tv["state_high"]], [.6, .6])
    for r in (.1, .2, .5):
        result, _ = transfer(p, q, [0., 0.], r, tv["state_high"])
        truth = min(4.*r, .8+.25*(r-.2))
        # A kink can leave O(2^-22) multiplier error after the fixed search.
        if not truth-TOL <= result["best"] <= truth+1.e-6:
            raise ArithmeticError("Jump control failed")
        yield dict(case="labels_only", shift=0., label_tv=tv["label_high"], state_tv=tv["state_high"],
                   marginal_tv=0., truth=truth, **result)


def geometry():
    """Compare vertex ceilings with direct regional integration for manufactured coefficients."""
    domain = EarthDomain.wgs84(-32.)
    law = geo.Continuation(geo.NORMALIZED_TRANSPORT, 4.5, tuple(np.linspace(0., 1., 16)), 0.)
    original = replace(law, mode=geo.CROSSWIND_POLAR)
    grid = mesh(domain, law.inner_radius_km, 0)
    design = (12., 2., 1.)
    c, d, _ = vertices(grid, design, law, 64)
    mass, total, error, _ = weights(grid, design[0], law, 4)
    labels = np.array([0, 89, 294, 430, 587, 631, 881])
    rows = np.arange(c.shape[1])
    b = .07*np.sin(.1*rows[None, :]+labels[:, None])
    C = .02*np.eye(len(rows))+.001*np.outer(np.cos(rows), np.cos(rows))
    value, _ = distribution(mass[:, labels], c, d, b, np.zeros_like(b), C)
    upper = logsumexp(value, axis=0)
    reach, ecc, _ = np.asarray(geo.SHAPES).T
    common = b.copy()
    common[:, 0] -= np.tile(geo.log_planar_amplification(design[0], reach, ecc), 3)[labels]/4.
    if error > TOL or not np.isfinite(total).all() or not np.all(c[:, 0] == 4.):
        raise ArithmeticError("Unexpected integrated vertex mass or intercept")
    for order in (2, 4):
        x, y = roots_legendre(order)
        direct = np.full(len(labels), -np.inf)
        weighted_area = delta = 0.
        for i, t in enumerate(x):
            r = .5*((1.-t)*grid.low+(1.+t)*grid.high)
            for j, a in enumerate(x):
                theta = grid.theta+a*grid.half
                xy = np.column_stack((r*np.sin(theta), r*np.cos(theta)))
                area = .5*(grid.high-grid.low)*grid.half*r*y[i]*y[j]
                weighted_area += area.sum()
                B = geo.basis(xy, 1., *design, "wrapped", law)
                m = geo.transported_mean(xy, 1., design[0], law)[labels].T+B@b.T
                check = geo.transported_mean(xy, 1., design[0], original)[labels].T+B@common.T
                delta = max(delta, np.max(np.abs(m-check)))
                var = np.sum((B@C)*B, axis=1)
                terms = m+(.5*var+np.log(area*1.e-5))[:, None]
                direct = np.logaddexp(direct, logsumexp(terms, axis=0))
        close(weighted_area/(np.pi*domain.rho_max**2), 1.)
        if delta > TOL or np.max(direct-upper) > TOL:
            raise ArithmeticError("Direct integration or shared field check failed")
        for label, a, z in zip(labels, direct, upper, strict=True):
            yield dict(order=order, shape=label, area_km2=weighted_area, vertex_mass_error=error,
                       field_error=delta, log_direct=a, log_ceiling=z)


def controls():
    return {"weighted": list(weighted()), "curves": list(curves()),
            "tilts": [tilt(rho, h, s) for rho in (-.8, 0., .8) for h in (-2., 1.) for s in (0., .5, 1., 2.)],
            "nonconvex": [disconnected()], "geometry": list(geometry())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    folder = parser.parse_args().output
    start = process_time()
    records = controls()
    folder.mkdir(exist_ok=True, parents=True)
    for name, rows in records.items():
        pd.DataFrame(rows).to_csv(folder/f"{name}.csv", index=False)
        print(name, len(rows))
    print("CPU s", process_time()-start)
