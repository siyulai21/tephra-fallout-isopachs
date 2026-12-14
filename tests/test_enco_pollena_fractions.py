"""Exact share selection, symmetry, continuous likelihoods and atomic ratio tests."""

from functools import partial

import numpy as np
import pytest
from scipy.integrate import quad

from scipy.stats import beta as beta_distribution

from benchmarks.wrapped_angular.enco_pollena_components import Forecast, tail
from benchmarks.wrapped_angular.enco_pollena_fractions import (
    GRID, check_positive, coefficients, continuous_laws, fit_shapes, laws, moments,
    predict, reflected, signed, weighted,
)
from benchmarks.wrapped_angular.enco_pollena_mask import RATIOS


def mixture():
    return Forecast(np.log(np.array([.47, .25, .28])),
                    np.array([-.8, .48, 1.6]), np.array([.17, .09, 1.4]))


def test_integer_training_product_and_reflection():
    expected = ((6, 1),)
    assert fit_shapes([1, 2], [1, 2]) == expected
    assert fit_shapes([0], [3]) == reflected(expected)
    assert fit_shapes([0, 2], [1, 2]) == ((1, 1),)
    assert fit_shapes([], []) == ((1, 1),)
    tied = fit_shapes([1], [2])
    assert tied == reflected(tied) == ((6, 6),)
    main = np.array([7, 2, 3, 7, 9, 18])
    total = np.array([8, 5, 5, 9, 11, 21])
    shape = fit_shapes(main, total)
    assert fit_shapes(total-main, total) == reflected(shape)
    values = {k: beta_distribution.logpdf(main/total, *k).sum() for k in GRID}
    assert set(shape) == {k for k in GRID if abs(values[k]-max(values.values())) < 1.e-10}
    with pytest.raises(ValueError):
        fit_shapes([3], [2])


def test_posterior_tilting_and_all_shapes_by_positive_mixture_quadrature():
    fc, ell = mixture(), np.log(.7)
    levels = ell+np.log(RATIOS)
    all_shapes = {str(k): (k,) for k in GRID}
    all_shapes["mix"] = ((1, 4), (4, 3), (2, 1))
    result = continuous_laws(fc, ell, levels, all_shapes)
    for r in range(7):
        current = result[str((r, 1)) if r else "threshold"].log_survival
        np.testing.assert_allclose(current, tail(fc, ell, levels, r), atol=1.e-12, rtol=0.)
    diag = check_positive(fc, ell, levels, all_shapes, result)
    assert diag["prediction_error"] < 1.e-10 and diag["log_normalizer_error"] < 1.e-10
    assert diag["integration_budget"] <= 1.e-8
    # Averaging the two densities before conditioning changes their relative
    # weights. A posterior formed by averaging normalized predictions would fail.
    raw = np.mean([np.exp(result[str(k)].log_normalizer) for k in all_shapes["mix"]])
    np.testing.assert_allclose(raw, np.exp(result["mix"].log_normalizer), rtol=1.e-12)


def ordinary_density(total, fc, part, shapes):
    y = np.log(total)
    w = np.exp(fc.logw-.5*np.log(2.*np.pi*fc.var)-.5*(y-fc.mu)**2/fc.var)
    h = np.mean([beta_distribution.pdf(part/total, *k) for k in shapes])
    # One 1/total from the lognormal total and a second from the revealed part.
    return w.sum()*h/total**2


def test_jacobian_in_ordinary_depth_unit_changes_and_mixture_ties():
    fc, part = mixture(), 1.1
    shapes = ((1, 3), (3, 1))
    levels = np.log(part*RATIOS)
    result = continuous_laws(fc, np.log(part), levels, {"test": shapes})["test"]
    mass = partial(ordinary_density, fc=fc, part=part, shapes=shapes)
    direct = np.array([quad(mass, x, np.inf, epsabs=1.e-12)[0] for x in np.r_[part, np.exp(levels)]])
    np.testing.assert_allclose(direct[0]*part, np.exp(result.log_normalizer), rtol=1.e-10)
    np.testing.assert_allclose(direct[1:]/direct[0], np.exp(result.log_survival), atol=1.e-10)
    fc.mu += np.log(100.)
    converted = continuous_laws(fc, np.log(100.*part), levels+np.log(100.), {"test": shapes})["test"]
    np.testing.assert_allclose(converted.log_normalizer, result.log_normalizer, atol=1.e-13)
    np.testing.assert_allclose(converted.log_survival, result.log_survival, atol=1.e-13)


def test_atomic_weighting_ties_and_vanishing_support():
    fc = mixture()
    ell = np.log(2.)
    levels = np.r_[ell+np.log(RATIOS), np.log(4.)]
    options = laws(((3, 1),), "main")
    uniform = continuous_laws(fc, ell, levels, options)["uniform"]
    totals = np.array([5, 4, 10, 6])
    exposed = np.array([4, 2, 2, 3])
    prob, cdf, z, fallback = weighted(fc, 4, 2, totals, exposed, uniform)
    y = np.log(2.*totals/exposed)
    terms = np.array([np.exp(fc.logw-.5*(q-fc.mu)**2/fc.var)/np.sqrt(2.*np.pi*fc.var) for q in y])
    raw = terms.sum(axis=1)
    assert not fallback
    np.testing.assert_allclose(z, np.log(raw.mean()))
    w = raw/raw.sum()
    np.testing.assert_allclose(prob, [1.-w[0], w[2], 0., 0., 0.], atol=1.e-12)
    np.testing.assert_allclose([cdf["cdf_left"], cdf["cdf_right"]], [w[0], 1.-w[2]])
    p, _, _, fallback = weighted(fc, 4, 2, totals, np.zeros_like(totals), uniform)
    assert fallback
    np.testing.assert_allclose(p, np.exp(uniform.log_survival[:-1]))


def test_both_reveals_have_the_same_predictions_after_swapping_arms():
    fc = mixture()
    main, total = np.array([8, 3, 4, 8]), np.array([9, 7, 8, 9])
    theta = fit_shapes(main, total)
    arms = {"main_high": "ash_high", "ash_high": "main_high"}
    first = predict(fc, theta, "main", 3, 5, main, total)[0]
    second = predict(fc, reflected(theta), "ash", 3, 5, main, total)[0]
    changed = predict(fc, theta, "main", 3, 31, main, total)[0]
    for key, (p, details, z, _) in first.items():
        alternative = second[arms.get(key, key)]
        np.testing.assert_array_equal(p, changed[key][0])
        np.testing.assert_array_equal(p, alternative[0])
        assert details == alternative[1]
        assert z == alternative[2] == changed[key][2]


def test_signed_sums_refuse_bad_condition_and_log_tail_stays_finite():
    bad = np.zeros((4, 2))
    with pytest.raises(ArithmeticError):
        signed(bad, coefficients(((1, 3),)))
    fc = Forecast(np.array([0.]), np.array([-60.]), np.array([1.]))
    terms = moments(fc, 0., np.array([0., 1.]), 6)
    assert np.isfinite(terms).all()
    assert (terms[:, 1] < terms[:, 0]).all() and (terms < -1000.).all()
    with pytest.raises(ValueError):
        moments(fc, 1., np.array([0.]), 6)
