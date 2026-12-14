"""Independent scalar roots, exact lognormal tails and positive disk quadrature controls."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erfcx, log_ndtr, logsumexp, ndtr

from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation, basis, transported_mean
from .enco_censored import CANDIDATES
from .enco_envelope import mesh, transport_ceiling
from .enco_moments import ORDERS, thresholds, upper_bounds
from .enco_oracle import CORE, LABEL, isotropic_volume
from .enco_rearrangement import STEPS, crossing, envelope
from .enco_screen import condition_all


def scalar_limit(log_m, sd, threshold):
    """Solve H(q)/q=T in normal-score space, independent of the tangent grid."""
    m = np.asarray(log_m)
    s = np.asarray(sd)
    target = np.log(threshold)
    if not np.any(s):
        return 0. if logsumexp(m) > target else -np.inf
    if logsumexp(m) >= target:
        return 0.

    def ratio(z):
        # Avoid subtracting two huge negative Gaussian log tail probabilities.
        if z + max_s < 0.:
            tail = -s*(z+.5*s)+np.log(erfcx(-(z+s)/np.sqrt(2.))/erfcx(-z/np.sqrt(2.)))
        else:
            tail = log_ndtr(z+s)-log_ndtr(z)
        return logsumexp(m+tail)-target

    max_s = s.max()
    low = -64.
    while ratio(low) < 0.:
        low *= 2.
        if low < -1.e18:
            raise ArithmeticError("Scalar tail unresolved")
    return log_ndtr(brentq(ratio, low, 10., xtol=5.e-14, rtol=2.e-14))


def one_normal(means, deviations, threshold):
    """Exact log probability for a monotone sum of lognormal variables."""
    target = np.log(threshold)
    m, s = np.asarray(means), np.asarray(deviations)
    if not s.any():
        return 0. if logsumexp(m) > target else -np.inf
    if (s == 0.).any() and logsumexp(m[s == 0.]) >= target:
        return 0.

    def residual(z):
        return logsumexp(m+s*z)-target

    low, high = -10., 10.
    while residual(low) > 0.:
        low *= 2.
    while residual(high) < 0.:
        high *= 2.
    return log_ndtr(-brentq(residual, low, high, xtol=5.e-14))


def opposed(means, sd, threshold):
    """Opposite Gaussian signs produce two tails around a single minimum."""
    (a, c), (b, d) = means, sd
    center = (np.log(d/b)+c-a)/(b+d)

    def residual(z):
        return np.logaddexp(a+b*z, c-d*z)-np.log(threshold)

    if residual(center) >= 0.:
        return 0.
    left, right = brentq(residual, -100., center), brentq(residual, center, 100.)
    return np.logaddexp(log_ndtr(left), log_ndtr(-right))


def independent(means, sd, threshold):
    """Condition on the first independent Gaussian and integrate the second tail."""
    (a, c), (b, d) = means, sd
    edge = (np.log(threshold)-a)/b

    def integrand(y):
        x = edge-y
        remaining = threshold*(-np.expm1(-b*y))
        return np.exp(-.5*x*x)/np.sqrt(2.*np.pi)*ndtr((c-np.log(remaining))/d)

    below, error = quad(integrand, 0., np.inf, epsabs=1.e-16, epsrel=1.e-11, limit=300)
    total = below+ndtr(-edge)
    if error > max(1.e-15, total*1.e-9):
        raise ArithmeticError("Poor independent tail integral")
    return np.log(total)


def verify(log_m, sd, levels, truth, **label):
    """Compare both finite grids and the seven-order result to independent roots."""
    m, s = np.asarray(log_m), np.asarray(sd)
    q = np.asarray(ORDERS)
    norms = logsumexp(m[None, :]+.5*(q[:, None]-1.)*s**2, axis=1)
    moment = np.minimum(0., (q[:, None]*(norms[:, None]-np.log(levels))).min(axis=0))
    br = crossing(m[:, None], s, levels)
    rows = []
    for j, threshold in enumerate(levels):
        limit = scalar_limit(m, s, threshold)
        if not truth[j] <= limit+1.e-8 <= moment[j]+2.e-8:
            raise ArithmeticError(f"Oracle and moment inequality failed at {label} {threshold}")
        for k, step in enumerate(STEPS):
            lower, upper = br.secant[k, 0, j], br.tangent[k, 0, j]
            if not lower <= limit+1.e-8 <= upper+2.e-8:
                raise ArithmeticError(f"Invalid implicit bracket at {label} {threshold}")
            rows.append(dict(**label, threshold_km3=threshold, step=step, log_truth=truth[j],
                             log_limit=limit, log_secant=lower, log_tangent=upper,
                             log_moment=moment[j], log_combined=min(moment[j], upper),
                             unresolved=bool(np.isneginf(lower) and np.isfinite(limit))))
    return rows


def paired():
    """Stress different dependence structures, deterministic ties and large log ranges."""
    rows = []
    levels = np.array([.5, 2., 10., 100., 1000.])
    means = np.array([.2, -.4])
    sd = np.array([.6, 1.1])
    for law in (one_normal, opposed, independent):
        truth = np.array([law(means, sd, t) for t in levels])
        if law is independent:
            swapped = np.array([law(means[::-1], sd[::-1], t) for t in levels])
            np.testing.assert_allclose(truth, swapped, atol=1.e-8, rtol=0.)
        rows.extend(verify(means+.5*sd**2, sd, levels, truth, law=law.__name__))
    for name, m, s, t in (
        ("constant", [0., 0.], [0., 0.], [1., 2., 3.]),
        ("mixed", [np.log(1.5), .2], [0., .9], [1., 1.5, 2., 3., 100.]),
        ("wide", [-900., -.125], [2., .5], [.5, 1., 11., 1.e10, 1.e100, 1.e300]),
        ("narrow", [0.], [1.e-7], [.99, 1., 1.0000002, 1.01]),
    ):
        m, s = np.asarray(m), np.asarray(s)
        rows.extend(verify(m+.5*s*s, s, np.asarray(t), [one_normal(m, s, v) for v in t], law=name))
    return rows


def isotropic():
    """The integral is exactly 100 exp(Z) for both zero-advection transport laws."""
    domain = EarthDomain.wgs84(-39.)
    t = np.sort(np.r_[20., 300., thresholds(domain)])
    truth = log_ndtr(np.log(100.)-np.log(t))
    shift = np.log(100./isotropic_volume(domain.rho_max))
    rows = []
    for mode in CANDIDATES:
        rows.extend(verify([np.log(100.)+.5], [1.], t, truth, mode=mode, level=-1, cells=1))
        continuation = Continuation(mode, 0., (0.,)*16)
        for level in (0, 1):
            grid = mesh(domain, 0., level)
            log_m = (transport_ceiling(grid, CORE, continuation)[:, LABEL] +
                     np.log(grid.area*1.e-5)+shift+.5)
            # All cells share the same random multiplier. Thus replacing
            # the sum by its total must leave the scalar limit unchanged.
            disk = verify(log_m, np.ones_like(log_m), t, truth, mode=mode, level=level, cells=len(log_m))
            for row in disk:
                reference = scalar_limit([logsumexp(log_m)], [1.], row["threshold_km3"])
                np.testing.assert_allclose(row["log_limit"], reference, atol=1.e-10, rtol=0.)
            rows.extend(disk)
    return rows


def reduced(mode):
    """Check a smaller wrapped prior with an independent positive disk rule."""
    data = Observations(
        xy=[[2., 1.], [2., 1.], [7., 4.], [-8., 9.]], log_value=[.3, -.15, .7, -.6],
        log_sd=[.12, .1, .05, 0.], row_ids=np.arange(4), censored=[False]*4,
        lower_censored=[False]*4, reported_minimum=[False, False, True, False])
    domain = EarthDomain.wgs84(-39.)
    settings = dict(scales=(48.,), noises=(.55,), geometries=((1., 1.),), archives=((.5, 30., 1.),))
    control, raw, clipped, best = upper_bounds(data, domain, mode, 0, **settings)
    res = envelope(data, domain, mode, 0, **settings)
    for name, old in (("raw", raw), ("clipped", clipped), ("best", best)):
        np.testing.assert_allclose(res[name], old, atol=1.e-10, rtol=0.)
    if res["components"] != 882 or control["components"] != res["components"]:
        raise ValueError("Incomplete reduced prior")
    full, logw = condition_all(data, domain, mode, **settings)
    group = full.groups[0]
    transform = full.continuation
    rows = []
    for order, bearings in ((6, 16), (10, 32)):
        blocks, deviations, area_sum = [], [], 0.
        for xy, area in earth_cells(domain, [0., 3., 30., 300., domain.rho_max], order, bearings, 8.):
            design = basis(xy, full.axis, *group.design, "wrapped", transform)
            prior = transported_mean(xy, full.axis, group.design[0], transform)
            variance = np.sum((design @ group.covariance)*design, axis=1)
            log_m = (prior.T + design @ group.beta.T + .5*variance[:, None]
                     + np.log(area*1.e-5)[:, None])
            blocks.append(log_m)
            deviations.append(np.sqrt(variance))
            area_sum += area.sum()
        np.testing.assert_allclose(area_sum, np.pi*domain.rho_max**2, rtol=5.e-6)
        m = np.vstack(blocks)
        result = crossing(m, np.concatenate(deviations), res["levels"])
        direct = logsumexp(logsumexp(m, axis=0)+logw)
        log_upper = logsumexp(result.tangent[1]+logw[:, None], axis=0)
        if direct > raw[0, 0]+np.log(res["levels"][0])+1.e-10:
            raise ArithmeticError("Positive quadrature exceeds the expectation upper bound")
        if (log_upper > res["lines"][1]+1.e-10).any():
            raise ArithmeticError("Investigate quadrature and envelope disagreement")
        for j, value in enumerate(res["levels"]):
            rows.append(dict(mode=mode, radial_order=order, bearings=bearings, cells=len(m),
                             components=len(logw), threshold_km3=value, quadrature_log_expectation=direct,
                             disk_log_expectation=raw[0, j]+np.log(value),
                             quadrature_log_tangent=log_upper[j], disk_log_tangent=res["lines"][1, j]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, run in (("paired", paired), ("isotropic", isotropic),
                      ("reduced", lambda: [r for m in CANDIDATES for r in reduced(m)])):
        rows = run()
        pd.DataFrame(rows).to_csv(args.output / (name+".csv"), index=False, float_format="%.15g")
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    main()
