import math

import numpy as np
import pytest

from benchmarks.wrapped_angular.mixture_tails import log_tails, one_sided_scores


def test_rare_and_saturated():
    z = np.array([[0, 9, -9, 40, -40]])
    left, right = log_tails([1], z)
    np.testing.assert_array_equal(left, right[[0, 2, 1, 4, 3]])
    assert left[0] == -math.log(2)
    p = 0.5 * math.erfc(9 / math.sqrt(2))
    assert 1 - p == 1 and left[1] < 0
    assert math.isclose(left[1], math.log1p(-p), rel_tol=4e-14)
    assert math.isclose(right[1], math.log(p), rel_tol=4e-15)
    assert left[3] == 0
    # Mills bounds even when a binary64 probability would underflow.
    log_density = -800 - 0.5 * math.log(2 * math.pi)
    assert log_density - math.log(40 + 1 / 40) < right[3] < log_density - math.log(40)


def test_mixture_tiny_component_and_order():
    # The small upper-tail contribution is almost entirely from the rare component.
    z = np.array([[13.0, 0.7, 1.2], [-1.0, 2.0, 0.2], [12.0, 0.4, -2.5]])
    w = np.array([0.3, 1e-24, 0.7])
    left, right = log_tails(w, z)
    assert math.isclose(
        math.exp(right[0]),
        0.5e-24 * math.erfc(-1 / math.sqrt(2))
        + 0.35 * math.erfc(12 / math.sqrt(2))
        + 0.15 * math.erfc(13 / math.sqrt(2)),
        rel_tol=2e-14,
    )
    assert left[0] < 0
    for sign, prob in ((-1, left), (1, right)):
        for j, row in enumerate(z.T):
            goal = math.fsum(
                v * math.erfc(sign * h / math.sqrt(2)) / 2 for v, h in zip(w, row, strict=True)
            ) / math.fsum(w)
            assert math.isclose(math.exp(prob[j]), goal, rel_tol=3e-14)
    for scale in (1, 7, 1 - 6e-13):
        q, p = log_tails(w[::-1] * scale, -z[::-1])
        np.testing.assert_allclose([p, q], [left, right], rtol=3e-14, atol=0)
    assert np.max(abs(np.logaddexp(left, right))) < 1e-15


def test_probability_never_exceeds_one_with_weight_drift():
    left, right = log_tails([0.5, 0.5 + 4e-16], np.array([[10.0], [10.0]]))
    assert left[0] < 0 and right[0] < -50


@pytest.mark.parametrize(
    "w,z",
    [
        ([], []),
        ([0], [[1]]),
        ([-1], [[1]]),
        ([1], [0]),
        ([1], [[2], [3]]),
        ([math.inf], [[0]]),
        ([1], [[math.nan]]),
    ],
)
def test_bad_tails(w, z):
    with pytest.raises(ValueError):
        log_tails(w, z)


def test_wide_weight_scales_and_strict_errors():
    tiny = math.ldexp(1, -1074)
    huge = np.finfo(float).max
    with np.errstate(all="raise"):
        equal = log_tails([huge, huge], [[1.0], [-1.0]])
        np.testing.assert_allclose(equal, [[-math.log(2)]] * 2, rtol=3e-13, atol=0)
        for k in (-1074, -20, 1021):
            w = [math.ldexp(x, k) for x in (3, 1, 4)]
            # Exact survival = (1 + 2 + 2*Phi(-20)) / 8 is indistinguishable from 3/8.
            a, b = log_tails(w, [[20.0], [-20.0], [0.0]])
            assert math.isclose(a[0], math.log(5 / 8), abs_tol=3e-13)
            assert math.isclose(b[0], math.log(3 / 8), abs_tol=3e-13)
        left, right = log_tails([huge, tiny], [[60.0], [-60.0]])
        assert left[0] == 0
        assert abs(right[0] - (math.log(tiny) - math.log(huge))) < 5e-13
        assert np.geterr()["under"] == "raise"
        for t in (tiny, math.ldexp(1, -1022), math.ldexp(1, -60)):
            a, b = log_tails([1.0, t], [[20.0], [19.0]])
            q = 0.5 * (math.erfc(20 / math.sqrt(2)) + t * math.erfc(19 / math.sqrt(2)))
            expected = math.log1p(-q / (1 + t))
            assert math.isclose(a[0], expected, rel_tol=2e-13) and b[0] < -200


def test_unrepresentable_log_and_invalid_inputs():
    with pytest.raises(ArithmeticError):
        log_tails([1.0], [[1e200]])
    for w, z in (([1 + 1j], [[0]]), ([1], np.array([[1j]]))):
        with pytest.raises(ValueError, match="real"):
            log_tails(w, z)


def test_training_only_bed_predictions_preserve_both_minimum_encodings():
    from src.empirical_isopach.core.distributions import Marginals
    from src.empirical_isopach.core.observations import Observations

    obs = Observations(
        xy=np.arange(12).reshape(6, 2),
        row_ids=[101, 99, 3, 17, 12, 22],
        log_value=[-2, 10, -10, 2, 3, -2],
        log_sd=[0, 0, 0, 0, 0, 1],
        censored=[False, False, True, True, False, True],
        lower_censored=[False, False, False, True, False, True],
        reported_minimum=[False, True, False, False, False, False],
        interval_log_upper=[np.nan, np.nan, np.nan, 3.1, np.nan, np.nan],
    )

    class Fit:
        data = obs.subset([0])

        def distribution(self, xy, noise, log_sd):
            np.testing.assert_array_equal(xy, obs.xy[[1, 2, 5]])
            assert noise
            np.testing.assert_array_equal(log_sd, [0, 0, 1])
            return Marginals([1], np.zeros((1, 3)), (1 + log_sd**2)[None, :])

    test = obs.subset([1, 2, 3, 4, 5])
    expected = math.log(0.5 * math.erfc(10 / math.sqrt(2)))
    for piece in (test, test.reported_bounds()):
        result = one_sided_scores(Fit(), piece)
        assert list(result) == [99, 3, 22]
        assert math.isclose(result[99], expected, rel_tol=2e-15)
        assert result[3] == result[99]
        assert math.isclose(result[22], math.log(0.5 * math.erfc(-1)), rel_tol=1e-14)
    assert test.reported_minimum[0] and not test.censored[0]
    assert one_sided_scores(Fit(), obs.subset([3, 4])) == {}
    for invalid in (obs, obs.subset([1, 1])):
        with pytest.raises(ValueError, match="unique"):
            one_sided_scores(Fit(), invalid)


def test_rescore_actual_regional_posterior(monkeypatch):
    from src.empirical_isopach.core.observations import Observations
    from src.empirical_isopach.models.wrapped_angular import regional

    # Reduce the numerical bank in this synthetic fit. No field inputs are needed.
    for name in ("GEOMETRIES", "NOISES", "SCALES", "ARCHIVES"):
        monkeypatch.setattr(regional, name, getattr(regional, name)[:1])
    train = Observations(
        [[1, 1], [2, 0], [0, 2], [4, 0]],
        [3, 2, 2, 1],
        [False] * 4,
        [0] * 4,
        [2, 3, 4, 5],
    )
    test = Observations(
        [[2, 1], [2, 1], [8, 3], [2, 1]],
        [2, 2, 0.5, 100],
        [False, True, True, False],
        [0.2, 0.2, 0.15, 0.2],
        [7, 8, 6, 9],
        reported_minimum=[True, False, False, True],
    )
    fit = regional.Posterior.fit(train, 40, power=6)
    got = one_sided_scores(fit, test)
    law = fit.distribution(test.xy, noise=True, log_sd=test.log_sd)
    expected = law.score(test.reported_bounds())
    np.testing.assert_allclose(list(got.values()), expected, rtol=1e-12, atol=1e-13)
    assert abs(np.logaddexp(got[7], got[8])) < 1e-15
    assert math.isfinite(got[9]) and got[9] < -50
