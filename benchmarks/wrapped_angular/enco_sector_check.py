"""Exact probabilities on manufactured fields and independent geographic checks."""

from itertools import product

import numpy as np
from scipy.special import ndtr, roots_legendre

from src.empirical_isopach.models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, LOCAL_DIRECTION, NORMALIZED_TRANSPORT, TAPERED_ADVECTION,
    Continuation, basis, transported_mean,
)
from .enco_sector import Cells, TOL, floors
from .enco_sector_geometry import ANGLES, AXES, Wedge, average_basis, transport_floor


def exact():
    result = []
    thresholds = np.array([.5, 1., 1.5, 2., 3., 8., 100., 10000.])

    def check(name, log_mean, loading, correct):
        b = np.asarray(loading, dtype=float)[None, :, None]
        m = np.asarray(log_mean, dtype=float)[None, :]
        x = floors(Cells(m, b, np.zeros_like(b)), thresholds)
        lower = np.exp(x.log_probability[0])
        if (lower > correct+TOL).any():
            raise ArithmeticError("Floor exceeded an exact probability")
        if name != "opposite":
            np.testing.assert_allclose(lower, correct, atol=TOL, rtol=0.)
        for j, level in enumerate(thresholds):
            result.append(dict(case=name, threshold=level, exact=correct[j], lower=lower[j],
                               method=x.method[0, j], log_mean=x.mean[0, j],
                               sd_low=x.sd_low[0, j], sd_high=x.sd_high[0, j]))

    check("one-cell", [0.], [0.], (thresholds < 1.).astype(float))
    check("two-disjoint", [0., 0.], [0., 0.], (thresholds < 2.).astype(float))
    expected = ndtr((np.log(3.)-np.log(thresholds))/.8)
    check("shared", np.log([1., 2.]), [.8]*2, expected)
    check("split", np.log([.1, .9, 2.]), [.8]*3, expected)
    opposite = 2.*ndtr(-np.arccosh(np.maximum(1., thresholds/2.)))
    check("opposite", [0., 0.], [1., -1.], opposite)
    return result


def direct(region, law, design, axis, bearing, order):
    """Independent product quadrature in squared radius and absolute angle."""
    t, w = roots_legendre(order)
    weight = (np.outer(w, w)*.25).ravel()
    squared = region.start**2+.5*(1.+t)*(region.end**2-region.start**2)
    absolute = ANGLES[bearing]+np.radians(region.left+.5*(t+1.)*(region.right-region.left))
    r = np.sqrt(squared)[:, None]
    xy = np.column_stack(((axis*r*np.sin(absolute)).ravel(), (r*np.cos(absolute)/axis).ravel()))
    values = basis(xy, axis, *design, continuation=law)
    mean = transported_mean(xy, axis, design[0], law)
    return weight @ values, mean[AXES == bearing] @ weight


def spatial():
    geometries = (
        (CROSSWIND_POLAR, 0.), (LOCAL_DIRECTION, .6),
        (NORMALIZED_TRANSPORT, 0.), (NORMALIZED_TRANSPORT, .6),
        (TAPERED_ADVECTION, 0.), (TAPERED_ADVECTION, .6),
    )
    patches = (
        (Wedge(12., 18., -2., 0.), 0),
        (Wedge(55., 80., 12., 20.), 3),
        (Wedge(475., 670., -90., -55.), 7),
        (Wedge(1900., 2700., 55., 90.), 14),
    )
    result = []
    for (mode, support), power, (region, direction) in product(geometries, (1, 2), patches):
        law = Continuation(mode, 9., tuple(np.linspace(.01, 1., 16)), support)
        design = (48., 1.4, power)
        c, d = average_basis(region, design, support)
        m = transport_floor(region, design[0], mode)
        check = [direct(region, law, design, 1.7, direction, k) for k in (14, 24)]
        (u, a), (v, b) = check
        basis_gap = np.max(np.abs(u-v))
        log_gap = np.max(np.abs(a-b))
        excess = np.max(np.abs(v-c[direction])-d[direction])
        transport = np.max(m[AXES == direction]-b)
        if not max(basis_gap, log_gap, excess, transport) <= TOL:
            raise ArithmeticError(("Offset-cell enclosure or quadrature failure", mode, power, region,
                                   basis_gap, log_gap, excess, transport))
        result.append(dict(mode=mode, support=support, power=power, **vars(region), bearing_index=direction,
                           basis_gap=basis_gap, log_gap=log_gap, basis_excess=excess,
                           transport_excess=transport, terms=len(a)))
    return result
