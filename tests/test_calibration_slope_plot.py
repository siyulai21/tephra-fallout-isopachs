"""Independent checks on the ordinary-precision illustration of two compatible fields."""

from fractions import Fraction as Q
from math import exp, pi

import numpy as np
import pytest
from scipy.integrate import quad

from benchmarks.wrapped_angular.calibration_slope_plot import DISK, Problem, paths, radial_sum
from benchmarks.wrapped_angular.calibration_slope_search import search


def test_segment_integrals_under_constant_and_extreme_rates():
    radius = np.array([0., 5., 14., 19., 101., 6400.])
    height = np.r_[4., 4., 4.-1.e-12, 4.-1.e-5, 0., -1500.]
    total = radial_sum(radius, height)
    assert total[0] == 0.
    for i, (x, y) in enumerate(zip(radius, radius[1:])):
        slope = (height[i+1]-height[i])/(y-x)
        direct = quad(lambda r: r*exp(height[i]+slope*(r-x)), x, y, epsrel=3.e-13)[0]
        assert total[i+1]-total[i] == pytest.approx(2.e-5*pi*direct, rel=2.e-12)
    with pytest.raises(ArithmeticError, match="decreasing"):
        radial_sum(radius, -height)
    with pytest.raises(ArithmeticError, match="decreasing"):
        radial_sum(-radius, height)


@pytest.mark.parametrize("sites, slow", [((1, 6, 11), Q(1, 30)), ((4,), Q(0))])
def test_report_centres_and_cumulative_ends(sites, slow):
    problem = Problem(sites, slow, Q(1, 3))
    switches = search(problem)[-1]["switches"]
    grid, ticks, reports, curves = paths(problem, switches, resolution=8)
    assert len(reports) == len(ticks) == len(sites)
    assert grid[0] == 0. and grid[-1] == float(DISK)
    assert np.all(curves[0][0] < curves[1][0])
    for (profile, integral), sign in zip(curves, [-1, 1], strict=True):
        levels = profile[np.searchsorted(grid, ticks)]
        expected = np.log1p(sign*float(problem.relative))
        np.testing.assert_allclose(levels-reports, expected, rtol=0., atol=5.e-13)
        assert np.all(np.diff(integral) >= 0.)
    assert curves[0][1][-1] == pytest.approx(25.)
    assert curves[1][1][-1] > 25.
    if slow == 0.:
        assert curves[1][0][-1] == curves[1][0][np.searchsorted(grid, sites[-1])]
