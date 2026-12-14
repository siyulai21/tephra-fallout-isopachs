"""Display-only cumulative mass checks using direct integration."""

from math import exp, pi

import numpy as np
from scipy.integrate import quad

from benchmarks.wrapped_angular.calibration_minimax_example import profiles


def test_nonnegative_cumulative_mass_includes_constant_at_zero_rate():
    radius = np.array([0., .01, 1., 42., 134., 2800., 12742.])
    atoms = [("0", "1.25"), ("1/10000", "72"), ("1/3", "200")]
    thickness, volume = profiles(radius, atoms)

    def field(r):
        return 1.25+72*exp(-r/10000.)+200*exp(-r/3.)

    def direct(r):
        points = [v for v in [1., 6., 36., 216.] if v < r]
        return 2.e-5*pi*quad(lambda u: u*field(u), 0., r, points=points)[0]

    np.testing.assert_allclose(thickness, [field(r) for r in radius], rtol=1.e-14)
    np.testing.assert_allclose(volume, [direct(r) for r in radius], rtol=1.e-12)
    assert np.all(np.diff(volume) > 0) and np.all(np.diff(thickness) < 0)
