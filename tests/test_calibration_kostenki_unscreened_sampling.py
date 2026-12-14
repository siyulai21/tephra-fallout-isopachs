"""Label, stream and completion checks on independent artificial mixtures."""

from math import log

import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks.wrapped_angular import calibration_kostenki_unscreened_gaussian as g
from benchmarks.wrapped_angular import calibration_kostenki_unscreened_precision as p
from benchmarks.wrapped_angular import calibration_kostenki_unscreened_sampling as s


def manufactured(shift):
    mean = np.array([[-2.], [1.]])+shift
    law = g.Conditional(np.log([.35, .65]), mean, np.array([.62]),
                        np.array([[0.]]), mean, np.eye(1), np.arange(1),
                        np.array([-np.inf]), np.array([.3]))
    return g.Group(law, g.proposal(*law.limits(), np.zeros((1, 1))), .5, {})


def test_extreme_log_weight_and_disallowed_nonmonotonicity():
    cdf, details = s.cumulative(np.array([1.e4, -1.e4, 1.e4+1., 9.e3]))
    assert details["underflows"] == 2 and details["empty_intervals"] == 2
    assert details["cumulative_error"] < 1.e-14
    assert set(s.labels(cdf, 0, 32)) == {0, 2}
    with pytest.raises(ValueError, match="CDF"):
        s.labels(np.array([.2, .4, .3, 1.]), 0, 32)
    with pytest.raises(ValueError, match="CDF"):
        s.labels(np.array([.5, .999]), 0, 32)
    with pytest.raises(ValueError, match="weight"):
        s.cumulative(np.array([.4, np.nan]))


def test_uniform_assignment_and_auxiliary_draws_have_specified_order():
    items = [manufactured(-1.), manufactured(2.)]
    first, receipt, counts = s.sample(items, pairs=1024, block=128)
    again, other, chosen = s.sample(items, pairs=1024, block=128, batch=71)
    assert receipt == other
    np.testing.assert_array_equal(counts, chosen)
    for key, values in first.items():
        np.testing.assert_array_equal(values, again[key])
    assert counts.sum() == 2048 and receipt["sampled_groups"] == 2
    assert receipt["ratio_underflows"] == 0
    assert receipt["event_error"] <= 1.e-12 and receipt["ratio_error"] <= 1.e-12
    m = np.concatenate([model.law.mean.ravel() for model in items])
    w = np.tile([.35, .65], 2)*ndtr(.3-m)
    w /= w.sum()
    exact = w@ndtr((m-log(1.4))/np.sqrt(.62+.25))
    result = p.invert(first)
    assert result.lower[3] <= exact <= result.upper[3]
    assert abs(result.mean[3]-exact) < 4./1024
    assert np.max(abs(counts.ravel()/2048-w)) <= 1./1024
    assert np.all(result.lower <= result.mean) and np.all(result.mean <= result.upper)
    assert result.max_error < 1.e-12


def test_reproduce_native_rng_sample_assignment_independently():
    m = 64
    cdf = np.array([.1, .25, .6, .82, 1.])
    for k in (0, 1):
        uniforms = np.random.default_rng([14072243, k, 0]).random(m)
        expected = [next(i for i, threshold in enumerate(cdf) if threshold*m > j+u)
                    for j, u in enumerate(uniforms)]
        np.testing.assert_array_equal(s.labels(cdf, k, m), expected)
    with pytest.raises(ValueError, match="sample"):
        s.sample([manufactured(0.)], 100, 17)
