"""Solve only analytic one-ring and artificial layouts before the 80 fixed cases."""

from fractions import Fraction as Q

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_minimax as bounds
from benchmarks.wrapped_angular import calibration_minimax_solver as search


def test_exact_rate_zero_and_grid_controls():
    sample = bounds.Survey("toy", (1,), 0, Q(1, 20), Q(1, 200))
    grid = search.rate_grid(sample, 256)
    assert len(grid) == 257 and grid[0] == 0. and grid[-1] == 1/3 and np.all(np.diff(grid) > 0)
    for rate in (Q(0), Q(1, 10**11), Q(1, 300), Q(1, 3)):
        checked = bounds.volume(rate)[0]
        assert float(search.kernel(float(rate))) == pytest.approx(float(checked[0]), rel=1.e-12)


@pytest.mark.parametrize("length,absolute", [(300, Q(0)), (300, Q(1, 200)), (0, Q(1, 200))])
def test_one_ring_at_one_km_has_known_global_optimum(length, absolute):
    sample = bounds.Survey("toy", (1,), length, Q(1, 20), absolute)
    result = search.solve(sample)
    checks = result["checks"]
    assert checks["target"], result
    small = bounds.damp(sample.start)
    large = bounds.damp(sample.end)
    f0 = bounds.volume(sample.start)[0]
    f1, moment = bounds.volume(sample.end)
    assert moment[0] > 5*f1[1]
    exact_min = (sample.rho*large[0]/f1[1]+sample.offset)*f0[0]/small[1]
    exact_max = (sample.rho*large[1]/f1[0]+sample.offset)*f0[1]/small[0]
    assert Q(checks["ratio_lower"]) <= exact_min <= exact_max <= Q(checks["ratio_upper"])
    assert bounds.audit(sample, result) == checks
    print("Analytic check", length, absolute, checks["ratio_lower"], checks["ratio_upper"])


def test_repaired_shared_report_at_a_remote_ring():
    toy = bounds.Survey("toy", (3, 65, 265, 4300, 9000), 300, Q(1, 200), Q(0))
    result = search.solve(toy)
    assert result["checks"]["target"], result
    assert result["examples"]["common_volume_fraction"] > 0
    assert bounds.pair(toy, result["examples"])[0] > toy.rho
    assert search.identity()["protocol"] == search.EXPECTED
