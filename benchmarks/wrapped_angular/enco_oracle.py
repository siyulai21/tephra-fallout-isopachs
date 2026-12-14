"""Closed-form Earth-volume and interval controls for the moment study."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, logsumexp, ndtr, roots_legendre

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import (
    NORMALIZED_TRANSPORT, SHAPES, TAPERED_ADVECTION, Continuation,
)
from .enco_envelope import mesh, posterior_bounds, transport_ceiling
from .enco_moments import (
    CELLS, EXTRA, ORDERS, PREVIOUS, Sectors, log_norms, log_upper_terms, sector_log_tails, thresholds,
)
from .enco_tilt import Conditional
from .sector_probability import Sector, mean_transport_floor

CORE = 12.
REACH = 300.
LABEL = SHAPES.index((REACH, 0., 0.))
EVENT = (-.4, .7)


def isotropic_volume(radius, scale=CORE, reach=REACH):
    """Integral of the unchanged zero-eccentricity, 100 cm transport kernel."""
    q = np.hypot(radius, scale)
    return 2.e-3*np.pi*scale**2/(1.+scale/reach)*(1.-scale/q*np.exp(-(q-scale)/reach))


def control(radius, bounded):
    """A single coefficient gives log(V/100) = 0.6 Z + 0.8 W."""
    m = int(bounded)
    return Conditional(
        (CORE, 1., 1.), np.zeros(1), np.array([[np.log(100./isotropic_volume(radius))]]),
        np.eye(1), np.full((m, 1), .6), np.zeros((1, m)), np.eye(m),
        np.full(m, EVENT[0]), np.full(m, EVENT[1]))


def exact(log_levels, bounded, order=64, powers=ORDERS):
    """Gaussian exceedance probabilities and joint moments in log units."""
    q = np.asarray(powers)
    joint = q*np.log(100.) + .5*q*q
    if not bounded:
        return log_ndtr(np.log(100.)-log_levels), joint, 0.
    lo, hi = EVENT
    log_mass = np.log(ndtr(hi)-ndtr(lo))
    joint += np.log(ndtr(hi-.6*q)-ndtr(lo-.6*q))
    x, w = roots_legendre(order)
    z = (.5*(hi+lo)+.5*(hi-lo)*x)[:, None]
    log_weights = np.log(w[:, None]*.5*(hi-lo)/np.sqrt(2.*np.pi))-.5*z*z
    # Direct, untilted integration after conditioning on the event reading.
    quadrature = logsumexp(log_weights+q*(np.log(100.)+.6*z)+.5*(.8*q)**2, axis=0)
    np.testing.assert_allclose(quadrature, joint, atol=1.e-11, rtol=0.)
    zscore = (np.log(100.)-log_levels+.6*z)/.8
    return logsumexp(log_weights+log_ndtr(zscore), axis=0)-log_mass, joint, log_mass


def controls(mode, bounded):
    """Compare both levels of the actual geometry against independent formulas."""
    domain = EarthDomain.wgs84(-39.)
    continuation = Continuation(mode, 0., (0.,)*16)
    t = np.sort(np.r_[20., 300., thresholds(domain)])
    truth, joint, event = exact(np.log(t), bounded)
    other, _, _ = exact(np.log(t), bounded, order=32)
    np.testing.assert_allclose(truth, other, atol=1.e-10, rtol=0.)
    component = control(domain.rho_max, bounded)
    p = posterior_bounds(component)
    if not p.lower.item()-1.e-12 <= event <= p.upper.item()+1.e-12:
        raise ArithmeticError("True event probability outside its enclosure")
    regions = [Sector(*x) for x in PREVIOUS + EXTRA]
    base = np.array([np.log(r.area*1.e-5)+mean_transport_floor(r, CORE, CELLS, mode)[LABEL]
                     for r in regions])
    basis = np.ones((len(regions), 1, 1))
    sectors = Sectors(basis, np.zeros_like(basis), base[:, None], np.zeros(1, int), len(PREVIOUS))
    lower = sector_log_tails(sectors, p, t)[:, 0] + p.lower - p.upper
    if np.any(lower > truth+1.e-10):
        raise ArithmeticError("Gaussian sector probability exceeds the oracle")
    tails, moments = [], []
    previous = None
    for level in (0, 1):
        grid = mesh(domain, 0., level)
        log_base = transport_ceiling(grid, CORE, continuation)[:, [LABEL]]+np.log(grid.area[:, None]*1.e-5)
        c = np.ones((len(grid.low), 1))
        norms = log_norms(log_base, c, np.zeros_like(c), p)
        upper_joint = np.asarray(ORDERS)*norms[:, 0]
        if np.any(upper_joint < joint-1.e-10) or (previous is not None and np.any(upper_joint > previous+1.e-10)):
            raise ArithmeticError("Whole-disk moment disagrees with the oracle or increases on subdivision")
        previous = upper_joint
        raw, clipped, best = log_upper_terms(component.loga, p.upper, norms, t)
        ceiling = np.minimum(0., best-p.lower)
        if ((ceiling < truth-1.e-10).any() or (best > clipped+1.e-10).any()
                or (clipped > raw+1.e-10).any()):
            raise ArithmeticError("Oracle probability exceeds the moment bound")
        identity = dict(mode=mode, interval=bounded, level=level, cells=len(grid.area),
                        unperturbed_km3=isotropic_volume(domain.rho_max))
        for j, order in enumerate(ORDERS):
            moments.append(dict(**identity, order=order, exact_joint_log_moment=joint[j],
                                upper_joint_log_moment=upper_joint[j]))
        for j, threshold in enumerate(t):
            tails.append(dict(**identity, threshold_km3=threshold, log_oracle=truth[j],
                              second_log_oracle=other[j], log_lower_original=lower[0, j],
                              log_lower=lower[1, j], log_upper_first=min(0., raw[0, j]-p.lower.item()),
                              log_upper=ceiling[j]))
    return tails, moments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, checks = [], []
    for mode in (NORMALIZED_TRANSPORT, TAPERED_ADVECTION):
        for bounded in (False, True):
            tails, moments = controls(mode, bounded)
            rows.extend(tails)
            checks.extend(moments)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, values in (("analytic.csv", rows), ("analytic-moments.csv", checks)):
        pd.DataFrame(values).to_csv(args.output / filename, index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
