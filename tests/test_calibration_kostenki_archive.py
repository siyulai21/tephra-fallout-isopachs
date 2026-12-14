"""Manufactured co-located readings and fail-closed source checks."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.empirical_isopach.models.wrapped_angular import geometry, regional
from benchmarks.wrapped_angular import calibration_kostenki_archive as k


def posterior():
    # Repeat one training location; one exact and one uncertain reading
    # there are correlated through the regional field and the local kernel.
    axis = 1.001
    data = SimpleNamespace(xy=np.array([[2., -8.], [2., -8.], [18., .5], [7., 9.]]),
                           log_sd=np.array([0., .25, .1, 0.]))
    cont = geometry.Continuation("crosswind-polar", 7., (.25,)*16)
    groups = {}
    physical = data.xy * [1./axis, axis]
    for j, fraction in enumerate((0., .5)):
        scale, amplitude, power, sigma, length = 12., 1., 2., .55, 30.
        m = geometry.transported_mean(data.xy, axis, scale, cont)
        B = geometry.basis(data.xy, axis, scale, amplitude, power, "wrapped", cont)
        gram = B @ B.T + sigma**2*fraction*geometry.local_kernel(physical, physical, length)
        groups[j] = regional.Group(scale, amplitude, power, sigma, fraction, length,
                                   m, B, gram, 1., sigma*np.sqrt(1.-fraction))
    parts = [(0, 1, [1., 2., 3., 0.]), (1, 300, [-1., 1., 2., 3.]),
             (1, 300, [0., 0., 1., 2.]), (0, 600, [0., 2., 3., -1.])]
    obj = regional.Posterior(axis, data, groups, parts, np.array([.1, .4, .3, .2]), {}, "wrapped", cont)
    obj._prepare()
    return obj


@pytest.mark.parametrize("xy", [[2., -8.], [0., 0.], [350., 90.]])
def test_shared_bed_and_local_preservation_recover_dense_gram(xy):
    model = posterior()
    arrays, cdf = k.extract(model, xy)
    law, checks = k.law_and_checks(arrays, 4, cdf, cdf)
    assert checks["maximum_mean_error"] < 1.e-11
    assert checks["maximum_common_error"] < 1.e-12
    assert checks["minimum_floor_slack"] > 0.
    np.testing.assert_allclose(law.independent_variance, np.array([1., .5, .5, 1.])*.55**2)
    assert law.mean[1] != law.mean[2] and law.common_variance[1] == law.common_variance[2]
    latent = model.distribution(np.array([xy]))
    assert np.max(np.abs(latent.means[1:3, 0]-law.mean[1:3])) > 1.e-8
    np.testing.assert_allclose(latent.means[[0, 3], 0], law.mean[[0, 3]], atol=1.e-13)
    assert abs(checks["cdf"]-cdf) <= 1.e-13


@pytest.mark.parametrize("name,delta,reason", [("independent", .01, "decomposition"),
                                               ("noise", .05, "decomposition"),
                                               ("direct_mean", 2.e-8, "disagrees"),
                                               ("direct_common", 5.e-8, "disagrees"),
                                               ("bed_variance", .1, "disagrees"),
                                               ("weights", np.nan, "incomplete")])
def test_bad_covariance_and_weight_guards(name, delta, reason):
    params, cdf = k.extract(posterior(), [4., 9.])
    params[name][1] += delta
    with pytest.raises(ValueError, match=reason):
        k.law_and_checks(params, 4, cdf, cdf)


def test_common_variance_and_archive_guards():
    params, cdf = k.extract(posterior(), [4., 9.])
    with pytest.raises(ValueError, match="one-bed"):
        k.law_and_checks(params, 4, cdf, cdf+1.e-6)
    params["direct_common"][0] = .01
    params["bed_variance"][0] = params["independent"][0]+.01
    with pytest.raises(ValueError, match="intercept"):
        k.law_and_checks(params, 4, cdf, cdf)


def test_duplicate_keys(tmp_path):
    path = tmp_path/"sites.csv"
    path.write_text("id,x\nother,2\n")
    with pytest.raises(ValueError, match="ambiguous"):
        k.target(path, "id")
    path.write_text("id,x\nother,2\nP06-K14,4\n")
    assert k.target(path, "id") == (3, {"id": "P06-K14", "x": "4"})
    path.write_text("id,x\nP06-K14,2\nP06-K14,4\n")
    with pytest.raises(ValueError, match="ambiguous"):
        k.target(path, "id")


def test_check_rejects_different_engine_or_ordered_state():
    with pytest.raises(ValueError, match="production"):
        k.check_fit(dict(commit="not-the-engine"), {})
    d = dict(commit=k.source.PRODUCTION, matches_report=True, posterior={"parts": "x"})
    with pytest.raises(ValueError, match="posterior"):
        k.check_fit(d, {"posterior": {"parts": "y"}})


def test_signed_design_references_are_self_consistent():
    assert k.protocol()["fold"] == k.previous()["protocol"]
