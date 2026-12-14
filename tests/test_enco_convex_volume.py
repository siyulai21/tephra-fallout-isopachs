"""Gaussian section and tangent controls without any fitted survey arrays."""
import numpy as np
import pytest
from scipy.special import log_ndtr, ndtr

from benchmarks.wrapped_angular import enco_convex_volume as volume
from benchmarks.wrapped_angular import enco_convex_volume_checks as check


def test_gaussian_tail_and_mills():
    controls = check.tail_checks()
    assert len(controls) == 13
    assert controls[0]["end"] == -104. and controls[-1]["end"] == 8.
    assert max(row["log_error"] for row in controls) < 1.e-8
    assert max(row["ratio_error"] for row in controls) < 1.e-8
    assert volume.mills(np.inf) == 0.
    with pytest.raises(ValueError):
        volume.mills(-np.inf)


def test_affine_equalities_and_guards():
    rows = check.affine()
    assert len(rows) == 56
    assert max(row["before_error"] for row in rows) < 1.e-8
    assert max(row["guarded_error"] for row in rows) < 1.e-8
    assert all(row["ceiling"] >= row["expected"]-1.e-13 for row in rows)


def test_subprobability_and_normalization_counterexample():
    rows = check.normalization()
    a, mid, b = rows
    assert mid["probit"] < .5*(a["probit"]+b["probit"])
    assert mid["joint_probit"] > .5*(a["joint_probit"]+b["joint_probit"])
    assert np.isclose(mid["probability"], .75)


def test_centred_and_translated_two_patch_controls():
    rows = check.patches()
    assert len(rows) == 36 and max(r["check_error"] for r in rows) < 1.e-8
    assert all(r["upper"] >= r["probability"]-1.e-8 for r in rows)
    assert all(r["alpha_target"] > 0. for r in rows)
    assert any(abs(r["alpha_target"]-r["alpha_source"]) > .25 for r in rows)


def test_conditional_ceiling_limits_and_equality():
    z = np.array([-104., -12., -.3, 0., 1., 6., 9.])
    tail, lost = volume.conditional_cap(z, 0., points=True)
    np.testing.assert_array_equal(tail, log_ndtr(-z))
    assert lost == 0
    same, lost = volume.conditional_cap(z, log_ndtr(z), points=False)
    np.testing.assert_array_equal(same, np.zeros(len(z)))
    assert lost == len(z)
    finite, lost = volume.conditional_cap(8., log_ndtr(8.01), points=False)
    assert lost == 0 and np.isfinite(finite) and finite < -34.
    with pytest.raises(ArithmeticError):
        volume.conditional_cap(.01, log_ndtr(0.), points=False)
    with pytest.raises(ValueError):
        volume.conditional_cap(.5, -.5, points=True)


def test_exact_unrestricted_formula_near_zero_amplitude():
    x = np.array([-40., -8., -1., -.0001, 0., .1, 100.])
    for s in (.0001, .2, 1., 4.):
        lower, audit = volume.support(x, s, np.inf, 0., 0.)
        t = np.maximum(s, np.sqrt(np.maximum(-2.*x, 0.)))
        np.testing.assert_allclose(ndtr(-lower), ndtr(x/t-.5*t), atol=1.e-9, rtol=0.)
        assert audit["closed_probability_error"] < 1.e-9
        assert audit["near_boundary"] >= 3


@pytest.mark.parametrize("a", [-40., -8., 0., 8., np.inf])
@pytest.mark.parametrize("s, c, b", [(.1, 0., 0.), (.08, .5, 1.2), (3.5, 3., 12.)])
def test_every_proposed_tangent_minorizes_over_large_slope_range(a, s, c, b):
    # Also test t values beyond both ends of the search. Evaluate S(t)
    # independently of the derivative and near-boundary square-root code.
    x = -.5
    proposals = volume.proposed_slopes(a, s, c, b, x)
    t = np.r_[s, s+np.geomspace(1.e-7, 1.e3, 257)]
    studied = .5*t*t+log_ndtr(a-t)-s*c-b*np.sqrt(np.maximum(0., t*t-s*s))
    lower, _ = volume.support(x, s, a, c, b)
    assert np.min((studied-x)/t) >= lower-1.e-8
    for w in proposals:
        tangent = volume.plane(w, a, s, c, b, x)
        assert np.min(studied-(tangent.value+tangent.slope*(t-w))) >= -1.e-8
        assert np.all((studied-x)/t >= tangent.lower-1.e-8)


def test_unbracketed_slopes_are_only_weaker_bounds():
    x = np.array([-5000., 5000.])
    lower, audit = volume.support(x, .3, np.inf, 0., 0.)
    assert audit["near_boundary"] == audit["beyond_search"] == 1
    assert lower[0] < 100.
    assert np.isclose(lower[1], .15-x[1]/.3)


def test_skipped_labels_remain_at_unit_cap():
    src = log_ndtr(np.array([-45., -40., 10., 1., -55.]))
    masses = np.array([-1., -40., -4., -41., -53.])
    cap, audit = volume.bound(-1000., .2, src, src, 0., 0., masses, points=False)
    assert audit["tiny_mass_labels"] == 2
    assert audit["very_rare_only"] == 1
    assert audit["finite_upper_truncated"] == 1
    assert audit["evaluated"] == 2
    assert np.isclose(audit["skipped_mass"], np.exp(masses[[0, 3, 4]]).sum())
    np.testing.assert_array_equal(cap[[0, 3, 4]], np.zeros(3))
    assert cap[1] < 0. and cap[2] < 0.
    cap, audit = volume.bound(0., .2, src, src, 0., 0., -50., points=False)
    assert audit["evaluated"] == 0 and np.all(cap == 0.)


def test_parameter_domain_and_endpoint_guards():
    for s in (0., -1., 4.1):
        with pytest.raises(ValueError):
            volume.support(0., s, 0., .2, .3)
    with pytest.raises(ValueError):
        volume.plane(1., 0., 1., .1, 1., .5)
    with pytest.raises(ValueError):
        volume.bound(0., 1., -.5, 0., 0., 0., 0., points=True)
    for mass in (np.inf, .1, -np.inf):
        with pytest.raises(ValueError):
            volume.bound(0., .3, 0., 0., 0., 0., mass, points=False)
