"""Preflight of all-label conditioning, truncated evidence and mixture contributions."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks.wrapped_angular import enco_joint_data as data
from benchmarks.wrapped_angular import enco_joint_mixture as engine
from benchmarks.wrapped_angular.enco_joint_gaussian import Limits
from benchmarks.wrapped_angular.enco_joint_limits import CUTS, ROLES
from benchmarks.wrapped_angular.enco_joint_study import paired_table


def test_independent_covariance_with_repeated_point_and_event_rows():
    # The first bounded row repeats the first exact location. The second
    # bounded row repeats the second. Keep independent logging errors.
    b = np.array([[4., .3, -.8], [4., .5, .1]]*2)
    auxiliary = np.array([[1., .5], [.5, 1.]]*2)
    gram = b@b.T+.3*auxiliary@auxiliary.T
    sd = np.array([.1, .2, .05, .05])
    k = gram+np.diag(sd**2+.3**2+1.e-9)
    mean = np.array([[.2, -.4]*2, [.01, .03]*2])
    y = np.array([.2, 1., -.3, -.1])
    obs = SimpleNamespace(log_value=y, log_sd=sd, censored=np.array([False, False, True, True]))
    prior = np.log([.55, .45])
    other = SimpleNamespace(gram=gram, basis=b, mean=mean, independent=.3, prior=.4)
    probe = np.array([[4., .2, -.3], [4., .5, .1]])
    drift = np.zeros((2, 2))
    l = np.linalg.cholesky(k)
    projected = np.linalg.solve(l, b)
    r = np.linalg.solve(l[:2, :2], (y[:2]-mean[:, :2]).T).T
    state = SimpleNamespace(loga=prior+np.log(.4)-np.log(l.diagonal()[:2]).sum()-.5*np.sum(r*r, axis=1),
                            mu=mean[:, 2:]+r@l[2:, :2].T, H=l[2:, 2:])
    fields = drift+r@projected[:2]@probe.T
    loading = probe@projected[2:].T
    residual = probe@(np.eye(3)-projected.T@projected)@probe.T
    checks = data.verify(obs, other, drift, probe, state, SimpleNamespace(log_shape_prior=prior),
                         fields, residual, loading)
    assert max(checks.values()) < 1.e-10
    with pytest.raises(ArithmeticError):
        data.verify(obs, other, drift, probe, state, SimpleNamespace(log_shape_prior=prior),
                    fields, residual, -loading)


def test_suffix_budget_keeps_all_labels_in_denominator():
    logw = np.log([.2, .2, .1, .5])
    event = np.array([.3, .3, .2, 1.e-9])
    weights, ranks, summary = data.rank(logw, event, event, True)
    assert ranks.tolist() == [1, 2, 3, 4]
    assert summary["retained"] == 3 and not summary["exceeds_goal"]
    assert summary["lower"] == pytest.approx(weights@event)
    assert summary["omitted"] == pytest.approx(5.e-10)
    n = data.MAX_KEEP+4
    _, ranks, summary = data.rank(np.zeros(n), np.ones(n), np.ones(n), True)
    assert np.array_equal(np.arange(1, n+1), ranks)
    assert summary["retained"] == data.MAX_KEEP and summary["exceeds_goal"]
    assert summary["omitted"] == pytest.approx(4./n)
    with pytest.raises(ArithmeticError):
        data.rank(logw, np.zeros(4), np.ones(4), True)
    with pytest.raises(ValueError):
        data.rank(logw, event, event, False)


def test_rank_extreme_tails_and_unit_reading_event():
    logw = np.array([0., -1.e4, -2., -2.])
    _, ranks, info = data.rank(logw, np.ones(4), np.ones(4), False)
    assert info["retained"] == 4 and ranks.tolist() == [1, 4, 2, 3]
    assert info["lower"] == info["upper"] == 1.
    assert info["point_underflows"] == 1
    assert info["tiny_reserve"] > 0.


def test_slot_redraw_retains_native_aliases_and_actual_weights():
    assignments = np.array([[2, 0], [2, 0], [2, 1], [4, 0]])
    weights = np.array([.4, .1, .4, .1])
    single = np.broadcast_to(np.array([1., .5, .25, 0.])[:, None, None], (4, len(ROLES), len(CUTS)))
    mass, labels = engine.labelled(assignments, weights, Limits(single, single))
    np.testing.assert_allclose(mass, [.5, .4, .1])
    np.testing.assert_allclose(labels.low[:, 0, 0], [.9**2, .25**2, 0.])
    np.testing.assert_allclose(labels.high, labels.low)
    assert mass@labels.high[:, 0, 0] == pytest.approx(.43)
    assert weights@(single[:, 0, 0]**2) == pytest.approx(.45)


def test_conditional_product_has_zero_and_tiny_denominator_guards():
    def exact(x):
        return Limits(np.asarray(x), np.asarray(x))
    event = Limits(np.array([0., 1.e-300, 0.]), np.array([.5, 1.e-300, 0.]))
    a = exact([.4, 5.e-301, 0.])
    b = exact([.1, 4.e-301, 0.])
    answer = engine.same_label(a, b, event)
    np.testing.assert_allclose(answer.low, [.08, 2.e-301, 0.], rtol=1.e-13, atol=0.)
    np.testing.assert_allclose(answer.high, [.1, 2.e-301, 0.], rtol=1.e-13, atol=0.)


def make_projection(n, k):
    y = np.array([[.4, .1], [-.5, .3], [.5, .5], [-.1, -.3], [.5, 0.]])[:, :n]
    residual = np.eye(len(y))*.8+np.ones((len(y), len(y)))*.3
    mean = np.arange(k*len(y)).reshape(k, -1)/10.
    cuts = np.broadcast_to(np.linspace(-.5, 1., len(CUTS)), (len(ROLES), len(CUTS)))
    G = np.array([[1., 0.], [-.2, .9]])[:n, :n]
    base = np.arange(2*k).reshape(k, 2)[:, :n]*.1
    low, high = np.array([-.8, -np.inf])[:n], np.array([.7, .9])[:n]
    return data.project(mean, residual, y, cuts, low, high, base, G)


@pytest.mark.parametrize("n", [0, 2])
def test_synthetic_joint_aggregation_and_coherent_recheck(n):
    model = make_projection(n, 3)
    weights = np.array([.45, .25, .3])
    w, ranks, audit = data.rank(np.log(weights), model.event.low, model.event.high, bool(n))
    objects = dict(models=[model], weights=w[None], ranks=ranks[None],
                   xy=np.arange(10).reshape(5, 2))
    result, orders, independent, records = engine.full(objects, audit)
    assert records[0]["kept"] == 3
    assert len(independent) == (4 if n else 70)
    assert len(orders) == (25 if n else 0)
    if n:
        assert np.abs(result["l"].low-result["h"].low).max() > .0001
    else:
        np.testing.assert_allclose(result["l"].low, result["h"].low, atol=1.e-15)
        check = np.einsum("i,ijk->jk", w, ndtr(model.x))
        np.testing.assert_allclose(result["m"].low, check, atol=2.e-9, rtol=0.)
    rows, fresh = paired_table("mocho-huilo" if n else "mocho-enco", result, result)
    assert len(rows) == len(fresh) == 70
    assert all(r["abs_j_low"] == r["abs_d_low"] == 0. for r in rows)
    if not n:
        assert all(r["delta_completion_high"] == 0. for r in rows)
