"""Spatial masks, mixed stratigraphic scope and nonlinear covariance checks."""
from dataclasses import replace
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from benchmarks import novarupta_sectors as sectors
from benchmarks import novarupta_triplet as study
from benchmarks.phase_triplet import moments


def test_log_sum_invariances_and_independent_sites():
    mu = np.array([[1., -1., .3], [.2, 1., .1]])
    c = np.array([[1., .4, -.1], [.4, .8, .2], [-.1, .2, .5]])
    k = np.array([[1., -.23], [-.23, 1.]])
    ref = moments(mu, c, k)
    np.linalg.cholesky(ref.cov)
    permutation = [2, 0, 1]
    ids = [0, 3, 1, 2, 4, 7, 5, 6]
    alt = moments(mu[:, permutation] + 2., c[np.ix_(permutation, permutation)], k)
    np.testing.assert_allclose(alt.mean, ref.mean[ids] + 2, atol=1e-10)
    np.testing.assert_allclose(alt.cov, ref.cov[np.ix_(ids, ids)], atol=1e-10)
    uncoupled = moments(mu, c, np.eye(2))
    np.testing.assert_allclose(uncoupled.cov[:4, 4:], 0.)
    with pytest.raises(ValueError):
        ref.project({2: 1.}, [2])
    with pytest.raises(ValueError):
        ref.project({2: 0.}, [4])


def test_equal_components_and_stein_identity():
    # With exchangeable components the three expected shares are exactly 1/3.
    # Gaussian integration by parts gives each cross covariance without any quadrature.
    k = np.array([[1., .73], [.73, 1.]])
    law = moments(np.zeros((2, 3)), np.eye(3), k)
    np.testing.assert_allclose(law.cov[0, 1:4], 1/3, atol=1e-11)
    np.testing.assert_allclose(law.cov[0, 5:8], .73/3, atol=1e-11)
    assert law.cov[0, 0] > 1/3 and law.mean[0] > np.log(3.)


def test_against_separate_four_dimensional_integration():
    # Direct tensor quadrature, 44 nodes per dimension, marginalizing out
    # the Gaussian common shift. Fixed before comparing implementations.
    sites = study.sites()
    index = {s.name: 4*i for i, s in enumerate(sites)}
    p = study.prior(sites, .5, 8., 80, 40)
    gap = [index[name] for name in study.GAP]
    first, last = gap[0], gap[-1]
    i = index["S3"]
    np.testing.assert_allclose(p.mean[[first, last]], [4.969404791936, 3.610032153200], atol=1e-9, rtol=0)
    np.testing.assert_allclose(p.cov[first, [first, last, i, i+2, index["S70"]+3]],
                               [1.725212432702, .422149602507, 1.309883249839, .338197897297, -.030037774086],
                               atol=1e-9, rtol=0)
    omit = dict(study.folds(sites, 2.))[study.GAP]
    obs = study.training(sites, omit, "main", "layers")
    assert len(obs) == 40
    pred, rms = p.project(obs, gap)
    np.testing.assert_allclose(pred, [4.866011594018, 5.466711721797, 4.837902637712, 3.511095847992],
                               atol=1e-9, rtol=0)
    np.testing.assert_allclose(rms, [.758130540884, .824321833715, .929651169921, .676195776299],
                               atol=1e-9, rtol=0)


def test_held_values_do_not_change_selection_or_forecasts():
    sites = study.sites()
    i = next(i for i, site in enumerate(sites) if site.name == "S70")
    altered = list(sites)
    altered[i] = replace(sites[i], e=8000., h=12000.)
    expected = study.prior(sites, .5, 8., 40, 20)
    for sample in (sites, altered):
        assert list(study.folds(sample, 2.)) == list(study.folds(sites, 2.))
        omit = dict(study.folds(sample, 2.))[("S70",)]
        p = study.prior(sample, .5, 8., 40, 20)
        for method in study.METHODS:
            obs = study.training(sample, omit, "main", method)
            assert all(k // 4 != i for k in obs)
            targets = [4*i+2, 4*i+3]
            original = study.training(sites, omit, "main", method)
            assert original == obs
            np.testing.assert_allclose(p.project(obs, targets), expected.project(original, targets))
    assert study.training(sites, set(), "main", "endpoints")[4*i] == 20.
    assert 4*i not in study.training(sites, set(), "main", "layers")
    assert 4*i+3 in study.training(sites, set(), "main", "layers")


def test_no_alias_leaks_and_no_invented_totals():
    sites = study.sites()
    assert all(s.name not in {"S65", "S76"} for s in sites)
    assert len(study.training(sites, set(), "main", "layers")) == 47
    for origin in sectors.ORIENTATIONS.values():
        for held, omit in sectors.exclusions(sites, origin):
            assert set(held) <= omit
            for pair in study.ALIASES:
                assert not pair & omit or pair <= omit
            for k in study.training(sites, omit, "main", "layers"):
                s = sites[k//4]
                assert s.name not in omit
                assert k % 4 != 0 or s.total is not None


def test_replay_all_forecasts():
    for name, payload in {**study.build(), "sectors.csv": sectors.build()}.items():
        pd.testing.assert_frame_equal(pd.read_csv(study.OUT / name), pd.read_csv(BytesIO(payload)),
                                      check_exact=False, rtol=1e-8, atol=2e-8)
