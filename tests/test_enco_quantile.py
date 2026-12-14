"""Stress the candidate full-mixture solver before any use in published fits."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from benchmarks.wrapped_angular.enco_quantile import quantiles
from src.empirical_isopach.core.distributions import Marginals


def test_logarithmic_tail_balance_resolves_apparently_flat_quantiles():
    # Equal Gaussian masses make the median the point with opposite z-scores.
    # Ordinary double precision rounds the CDF to 0.5 almost throughout the gap.
    law = Marginals([.5, .5], [[0., 1000., 6.], [300., -1000., 6.]], [[1., 4., 1.], [4., 1., 1.]])
    q = quantiles(law, [.5])[0]
    np.testing.assert_allclose(q, [100., -1000./3., 6.], rtol=0., atol=2.e-11)
    # A probability only 2^-44 higher is on the left flank of the upper mode.
    p = .5 + 2.**-44
    x = quantiles(law, [p])[0]
    np.testing.assert_allclose(x[:2], [300.+2.*ndtri(2.*p-1.), 1000.+2.*ndtri(2.*p-1.)],
                               rtol=0., atol=2.e-10)


def test_batched_quantiles_against_independent_bracketing_and_permutations():
    rng = np.random.default_rng(5517)
    n, k = 4096, 9
    w = np.exp(rng.uniform(-12., 1., n))
    w /= w.sum()
    mu = rng.normal(size=(n, k))*np.geomspace(.01, 40., k)
    mu[:, -3:] += rng.choice([-200., 700.], (n, 1))
    sd = np.exp(rng.uniform(-3., 2., (n, k)))
    law = Marginals(w, mu, sd**2)
    levels = np.asarray([.025, .25, .5, .75, .975])
    q = quantiles(law, levels)
    assert np.all(np.diff(q, axis=0) > 0.)
    for p, x in zip(levels, q, strict=True):
        np.testing.assert_allclose(law.cdf(x), p, atol=2.e-12, rtol=0.)
        for j in range(k):
            def residual(value):
                return w @ ndtr((value-mu[:, j])/sd[:, j]) - p
            root = brentq(residual, -2000., 2000., xtol=1.e-13)
            assert abs(root-x[j]) < 2.e-9
    order = rng.permutation(n)
    shuffled = Marginals(w[order], mu[order], sd[order]**2)
    np.testing.assert_allclose(quantiles(shuffled, levels), q, atol=2.e-9, rtol=0.)
    for j in (0, k-1):
        separate = Marginals(w, mu[:, [j]], sd[:, [j]]**2)
        np.testing.assert_allclose(quantiles(separate, levels)[:, 0], q[:, j], atol=2.e-9, rtol=0.)


def test_historical_stalled_column_and_degenerate_variance_floor():
    law = Marginals(
        [.45713109, .08083475, .46203416],
        [[32.47111056, 1., 0.], [-94.11594075, 0., 0.], [-93.39585656, 2., 0.]],
        [[.526291972, .7, 0.], [.0190500188, .8, 0.], [141.934305, 1., 0.]],
    )
    levels = np.asarray([.025, .25, .5, .75, .975])
    for p, x in zip(levels, quantiles(law, levels), strict=True):
        np.testing.assert_allclose(law.cdf(x), p, rtol=0., atol=2.e-12)
        np.testing.assert_allclose(x, law.quantile(p), rtol=0., atol=1.e-9)
        assert x[-1] == pytest.approx(1.e-8*ndtri(p), abs=1.e-18)


def test_single_component_and_invalid_probabilities():
    law = Marginals([1.], [[2., 3.]], [[1., 9.]])
    levels = np.array([.75, .25, .5, .75])
    np.testing.assert_allclose(quantiles(law, levels), law.means + ndtri(levels[:, None])*[1., 3.])
    assert quantiles(law, []).shape == (0, 2)
    for bad in ([0.], [1.], [.5, np.nan], [[.3]]):
        with pytest.raises(ValueError):
            quantiles(law, bad)


def test_low_but_nonzero_density_preserves_log_location():
    # Here F(0) differs from the target by < 1e-12, the density is above
    # 1e-8 and the correct location is still about 2.5e-5 away from zero.
    offset = 5.8
    law = Marginals([.5, .5], [[-offset], [offset]], [[1.], [1.]])
    p = .5 + 5.e-13
    root = brentq(lambda x: .5*(ndtr(x-offset)-ndtr(-x-offset))-(p-.5), -.1, .1, xtol=1.e-15)
    assert abs(root) > 1.e-5
    assert abs(quantiles(law, [p])[0, 0]-root) < 1.e-11


def test_plateau_balance_is_invariant_to_unnormalized_and_zero_weights():
    from types import SimpleNamespace

    # Five binary values of 0.1 sum to slightly more than 0.5 in exact
    # arithmetic. Subtracting a rounded target can shift a root by hundreds.
    for weight in (.1, .1*(1.+5.e-8), .1*(1.-1.e-15)):
        law = SimpleNamespace(
            weights=np.r_[0., np.full(10, weight)],
            means=np.repeat([1.e9, 0., 300.], [1, 5, 5])[:, None],
            variances=np.repeat([1., 1., 4.], [1, 5, 5])[:, None],
        )
        assert abs(quantiles(law, [.5])[0, 0]-100.) < 1.e-10
        law.weights[:] = 0.
        with pytest.raises(ValueError, match="positive total"):
            quantiles(law, [.5])
        law.weights[:2] = [-1., 2.]
        with pytest.raises(ValueError, match="nonnegative"):
            quantiles(law, [.5])


def test_probability_budget_is_conservative_for_moved_gaussian_mixtures():
    from benchmarks.wrapped_angular.enco_quantile import LOG_ATOL, probability_budget

    # Use tiny sigmas to resolve the CDF change without numerical cancellation.
    sigma = np.array([1.e-8, 2.e-8, 1.e-7])
    weight = np.array([.1, .4, .5])
    for z in (-2., 0., 1., 6.):
        mean = sigma * np.array([z, 0., .5])
        slope = np.dot(weight, np.exp(-.5*(mean/sigma)**2)/sigma)/np.sqrt(2.*np.pi)
        for x in np.linspace(-5.e-9, 5.e-9, 11):
            bounds = probability_budget(slope, abs(x), sigma.min())
            cdf = ndtr((np.array([x-LOG_ATOL, x, x+LOG_ATOL])[:, None]-mean)/sigma) @ weight
            assert 0. < bounds <= np.diff(cdf).min()


def test_mixture_timing_checks_full_cdf_and_location_brackets():
    from benchmarks.wrapped_angular.enco_timing import matched

    law = Marginals([.75, .25], [[2., -.5], [4., .1]], [[1., 2.], [1., 2.]])
    result = matched(law, repeats=2)
    assert result["max_abs_log_cm_difference"] < 1.e-9
    assert result["candidate_cdf_residual"] < 1.e-12
    assert result["unresolved_brackets"] == 0
    assert result["min_bracket_margin"] > 1.e-12


def test_archived_timing_receipts_cover_all_cases_and_pass_both_error_checks():
    from pathlib import Path

    import pandas as pd
    from benchmarks.wrapped_angular.enco_timing import CASES, REGIONS, LOG_ATOL

    root = Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance"
    d = pd.read_csv(root / "enco-quantiles/timings.csv")
    assert len(d) == len(CASES)*len(REGIONS)
    assert set(zip(d.slug, d.region, strict=True)) == {(s, r) for s in CASES for r in REGIONS}
    assert (d.groupby("slug")["posterior_sha256"].nunique() == 1).all()
    assert d.posterior_sha256.str.fullmatch(r"[0-9a-f]{64}").all()
    assert ((d.locations == 96) & (d.repeats == 3) & (d.components > 0)).all()
    assert (d[["baseline_cpu_s", "candidate_cpu_s"]] > 0.).all().all()
    np.testing.assert_allclose(d.speedup, d.baseline_cpu_s / d.candidate_cpu_s, rtol=1.e-9)
    assert (d.candidate_cdf_residual < 1.e-12).all()
    assert ((d.min_bracket_margin > 0.) & (d.unresolved_brackets == 0)).all()
    assert ((d.log_tolerance == LOG_ATOL) & (d.max_abs_log_cm_difference < LOG_ATOL)).all()
