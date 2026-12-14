"""Angular profile illustration uses the exact site values and attained means."""

import numpy as np
import pytest
from scipy.integrate import quad

from benchmarks.wrapped_angular.calibration_bearings import roster
from benchmarks.wrapped_angular.calibration_bearings_plot import example, inventory


def test_two_cone_means_and_all_shared_readings():
    low, high = example(np.arange(8)*45.)
    np.testing.assert_allclose(low, np.ones(8), atol=2.e-14)
    np.testing.assert_allclose(high, np.ones(8), atol=2.e-14)
    x = 3*np.pi/8
    for j, target in [(0, -np.expm1(-x)/x), (1, np.expm1(x)/x)]:
        observed = quad(lambda a: example(a)[j], 0., 45., points=[22.5])[0]/45.
        assert observed == pytest.approx(target, abs=1.e-12)


def test_missing_angular_brackets_are_visible():
    rows = [dict(key=k, target="True", factor_lower="1.1", factor_upper="1.10001") for k in roster()]
    rows[0] = dict(key=rows[0]["key"], target="False")
    observed = inventory(rows)
    assert len(observed) == 48 and np.isnan(list(observed.values())).sum() == 1
    with pytest.raises(ArithmeticError, match="Incomplete"):
        inventory(rows[1:])
    with pytest.raises(ArithmeticError, match="Invalid angular result"):
        inventory(rows+rows[:1])
