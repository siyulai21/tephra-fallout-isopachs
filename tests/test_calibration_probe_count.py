"""Manufactured rank and noise checks for the generic exact-evaluation threshold."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.linalg import qr
from scipy.special import ndtr

from src.empirical_isopach.models.wrapped_angular.geometry import (
    SHAPES, Continuation, basis, transported_mean,
)

GEOMETRY = Continuation("local-direction", .01, (.5,)*16, .35)


def ring(radius, n):
    angle = (2*np.pi/n)*np.arange(n)
    return radius*np.column_stack((np.sin(angle), np.cos(angle)))


@pytest.mark.parametrize("scale,power,count", [(3., 1., 120), (12., 1., 126), (12., 2., 126)])
def test_full_row_rank_witness_with_and_without_active_local_columns(scale, power, count):
    xy = np.vstack([ring(r, 24) for r in np.geomspace(.2, 11500., 20)])
    values = basis(xy, 1., scale, 1., power, "wrapped", GEOMETRY)
    if scale == 3.:
        np.testing.assert_array_equal(values[:, 120:], 0.)
    matrix = values[:, :count]
    scaled = matrix/np.linalg.norm(matrix, axis=0)
    # Select one witness deterministically. Genericity uses analyticity in the proof.
    _, _, pivots = qr(scaled.T, pivoting=True, mode="economic")
    witness = scaled[pivots[:count]]
    singular = np.linalg.svd(witness, compute_uv=False)
    assert singular[-1]/singular[0] > 1.e-11
    assert np.linalg.matrix_rank(witness) == count


def test_one_ring_masks_reach_but_can_separate_angular_dilution():
    xy = ring(30., 18)
    coefficients = basis(xy, 1., 12., 1., 1., "wrapped", GEOMETRY)
    assert np.linalg.matrix_rank(coefficients) == 17
    means = transported_mean(xy, 1., 12., GEOMETRY)
    quiet = means[SHAPES.index((30., 0., 0.))]
    other = means[SHAPES.index((100., 0., 0.))]
    offset = (quiet[0]-other[0])/coefficients[0, 0]
    assert abs(offset) > 1.e-3
    np.testing.assert_allclose(quiet, other+offset*coefficients[:, 0], atol=2.e-14)
    finite = means[len(SHAPES)+SHAPES.index((100., .98, 0.))]
    # This alternating contrast kills all harmonics through order eight.
    contrast = (-1.)**np.arange(18)/18.
    np.testing.assert_allclose(contrast@coefficients, 0., atol=1.e-14)
    assert abs(contrast@(finite-quiet)) > 1.e-5
    # Shared noise cancels, but a positive independent nugget does not.
    common = np.full((18, 18), .3**2)
    assert abs(contrast@common@contrast) < 1.e-15
    full = common+.1**2*np.eye(18)
    assert contrast@full@contrast == pytest.approx(.1**2/18)


def test_positive_nugget_reduces_two_point_total_variation():
    def density(x):
        return np.exp(-.5*x*x)/np.sqrt(2.*np.pi)

    for delta in (.2, 1., 4.):
        overlap = quad(lambda x: min(density(x), density(x-delta)), -np.inf, delta/2)[0]
        overlap += quad(lambda x: min(density(x), density(x-delta)), delta/2, np.inf)[0]
        distance = 2.*ndtr(delta/2)-1.
        assert 0 < distance < 1 and 1.-overlap == pytest.approx(distance, abs=1.e-12)


def test_distinct_spectral_crossings_and_positive_wrapped_denominator():
    from fractions import Fraction as Q

    # The PROBES bounds hold for normalized squared weights term by term.
    t = Q("1.06")
    lo, hi = Q(".466"), Q(".467")
    assert 1-2*hi*t > 0
    for m in range(2, 8):
        assert hi**((m+1)**2)*t < lo**(m*m)
    D = Q("12742.014361836")

    def after_rim(x, s):
        return x*(1-x/D**2)/(x+s*s)

    # For each negative target both rational functions cross it exactly
    # once beyond the rim. Their ordering is strict for every x > D².
    for x in (D**2+1, 2*D**2, 3*D**2):
        assert after_rim(x, 12) < after_rim(x, 48) < 0
        for s in (12, 48):
            assert s*s-x*(x+2*s*s)/D**2 < 0
    assert after_rim(3*D**2, 48) < -t


def test_local_residuals_have_different_radial_ratios_across_scales():
    x = np.array([9., 2500.])
    for m in (1, 2, 3):
        columns = np.array([1.-((x+9.)/(x+s*s))**(m/2.) for s in (12., 48.)])
        assert abs(np.linalg.det(columns)) > .1
