"""Finite-evaluation theorem. Verify exact spectral bounds and a changed-knot example."""

from fractions import Fraction as F

import numpy as np
import pytest

from src.empirical_isopach.models.wrapped_angular.geometry import (
    BANDS, Continuation, basis, heat_weights,
)


def test_simple_zero_of_second_reference_variance_away_from_first():
    left, right = F("1.05"), F("1.06")
    # dT2(-t)/dt = -1+t/8-t^2/27 is strictly negative (negative discriminant).
    assert F(1, 8)**2 < F(4, 27)
    for t, value in [(left, 5980500), (right, -5804656)]:
        assert 1296 * 10**6 * (1-t+t*t/16-t**3/81) == value
    assert 1-right+left**2/4-right**3/9 > F(".08")


@pytest.mark.parametrize(
    "p,n,d,start,end,f_low,f_high",
    [
        (1, 108, 85, ".674", ".675", "-.777", ".369"),
        (2, 1764, 2689, ".466", ".467", "-6.92", "3.15"),
    ],
)
def test_curvature_and_nonzero_wrapped_variance(p, n, d, start, end, f_low, f_high):
    original = [F(1)] + [F(1, m**(2*p)) for m in range(1, 4)]
    assert sum(m*m*w for m, w in enumerate(original))/sum(original) == F(n, d)

    def score(q):
        return 2*sum((d*m*m-n)*q**(m*m) for m in range(1, 9)) - n

    lo, hi = F(start), F(end)
    assert score(lo) < F(f_low) < 0 < F(f_high) < score(hi)
    left, right = F("1.05"), F("1.06")
    low = high = F(1)
    weights = [F(float(v)) for v in heat_weights(float(p))]
    assert len(weights) == 9
    for m in range(1, 9):
        a, b = 2*lo**(m*m), 2*hi**(m*m)
        assert a < (weights[m]/weights[0])**2 < b
        lower, upper = a*left**m, b*right**m
        low += -upper if m % 2 else lower
        high += -lower if m % 2 else upper
    if p == 1:
        assert high < F("-.010")
    else:
        assert low > F(".111")


def test_equal_outer_fields_different_vent_when_geometry_changes():
    # Same isotropic transport and same coefficient for the first radial band.
    xy = np.array([[0., 0.], [9., 7.], [-20., 5.], [35., 0.]])
    fields = []
    for knot in (1., 5.):
        law = Continuation("crosswind-polar", knot, (.5,)*16)
        field = basis(xy, 1., 3., 1., 2., "wrapped", law)[:, 1]
        assert field[0] == pytest.approx((knot*knot/(knot*knot+BANDS[0]**2))**3/np.sqrt(3.))
        fields.append(field)
    np.testing.assert_array_equal(fields[0][1:], fields[1][1:])
    assert fields[0][0] < fields[1][0]
