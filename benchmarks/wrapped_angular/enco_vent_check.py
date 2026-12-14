"""Directional finite differences of the production trend and basis at the vent."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.models.wrapped_angular import geometry as geo
from .enco_radial_prior import CAPS, GEOMETRIES, SCALES, contraction
from .enco_vent import (
    ECCENTRICITY, REACH, TOL_DERIVATIVE, curvature, dipole, discrepancy, gradient, still_air,
)


# Use signed samples at five successive scales. The final two Richardson
# steps suppress even truncation terms without subtracting at machine scale.
H = .08/2.**np.arange(5)
THETA = np.array([.39, 1.71])
DIRECTION = np.column_stack((np.sin(THETA), np.cos(THETA)))
AXIS = 1.00037
TAPER = geo.TAPERED_ADVECTION


def refine(d):
    """Central differences at halving steps have leading O(h²) errors."""
    a = (4.*d[..., 1:]-d[..., :-1])/3.
    b = (16.*a[..., 1:]-a[..., :-1])/15.
    return b[..., -1]


def signed(d, target, label):
    estimate = refine(d)
    error = discrepancy(estimate, target, TOL_DERIVATIVE)
    mask = np.abs(target) > TOL_DERIVATIVE
    if not np.array_equal(np.sign(estimate[mask]), np.sign(target[mask])):
        raise ArithmeticError("Wrong sign of a resolved derivative")
    return {label+"_coarse": np.max(np.abs(d[..., 0]-target)),
            label+"_fine": np.max(np.abs(d[..., -1]-target)), label+"_richardson": error}


def control(design, law):
    """All mean shapes and two independent displacements for given test coefficients."""
    scale, amplitude, power = design
    displacements = (DIRECTION[:, None, :]*H[None, :, None]).reshape(-1, 2)
    points = np.vstack((np.zeros((1, 2)), displacements, -displacements))*[AXIS, 1./AXIS]
    mean = geo.transported_mean(points, AXIS, scale, law)
    basis = geo.basis(points, AXIS, *design, "wrapped", law)
    n = len(mean)
    shape = np.arange(n)
    # Sign-changing coefficients include all angular bands and both dipoles.
    row = np.sin(.7+.29*np.arange(basis.shape[1]))+.3*np.cos(1.1*np.arange(basis.shape[1]))
    beta = np.broadcast_to(row, (n, len(row)))
    # Subtract the separate centre values before adding the terms.
    x = mean-mean[:, :1]+(basis-basis[:1])@row
    pos, neg = np.split(x[:, 1:].reshape(n, 2, len(DIRECTION), len(H)), 2, axis=1)
    pos, neg = pos[:, 0], neg[:, 0]
    first = (pos-neg)/(2.*H)
    expected = gradient(scale, law, shape, beta)@DIRECTION.T
    errors = signed(first, expected, "gradient")
    if not dipole(scale, law):
        mean_k, w = curvature(design, law)
        expected_k = np.broadcast_to((mean_k+w@row[1:8])[:, None], expected.shape)
        errors.update(signed((pos+neg)/H**2, expected_k, "curvature"))

    # Direct log E[Y(x)/Y(0)] for a Gaussian coefficient prior. This check
    # uses the actual weight vectors at both points, no derivative expansion.
    increment = np.square(basis-basis[:1]).sum(axis=1)
    calm = np.flatnonzero(ECCENTRICITY == 0.)
    median, average = still_air(scale, REACH[calm], law.support)
    still = mean[calm]-mean[calm, :1]
    for cap in (None, *CAPS):
        log_ratio = still+.5*increment*(1. if cap is None else contraction(increment, cap)**2)
        y = log_ratio[:, 1:].reshape(len(calm), 2, len(DIRECTION), len(H)).mean(axis=1)/H**2
        errors.update(signed(y, np.broadcast_to(average[:, None], y.shape[:-1]),
                             "mean" if cap is None else f"mean_{int(cap)}"))
    target = still[:, 1:].reshape(len(calm), 2, len(DIRECTION), len(H)).mean(axis=1)/H**2
    errors.update(signed(target, np.broadcast_to(median[:, None], target.shape[:-1]), "median"))
    return dict(mode=law.mode, inner_km=law.inner_radius_km, support=law.support, opposing=law.upwind_variance[0],
                scale_km=scale, amplitude=amplitude, power=power, **errors)


def controls():
    for inner, support, opposing in product((0., 8.), (0., .37, 1.), (0., .41, 1.)):
        original = geo.LOCAL_DIRECTION if support else geo.CROSSWIND_POLAR
        for mode, scale, (a, p) in product((original, geo.NORMALIZED_TRANSPORT, TAPER), SCALES, GEOMETRIES):
            law = geo.Continuation(mode, inner, (opposing,)*16, support)
            yield control((scale, a, p), law)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    output = cli.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(controls())
    print(df.filter(regex="_(?:coarse|fine|richardson)$").max())
    df.to_csv(output/"derivatives.csv", index=False, float_format="%.15g")
