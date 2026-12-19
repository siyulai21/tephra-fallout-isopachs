"""Identities, conditional integration and saved diagnostics for the three-field study."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.optimize import check_grad
from scipy.special import logsumexp
from scipy.stats import multivariate_t

from benchmarks import novarupta_allocation as comparison
from benchmarks import novarupta_coherence as diagnostic
from benchmarks import novarupta_triplet as study
from src.empirical_isopach.models.phase_allocation import Allocation, Conditional, predict_layers
from benchmarks.phase_triplet import moments


def test_jensen_diagnostic_and_general_counterexample():
    replay = pd.read_csv(BytesIO(diagnostic.build()))
    pd.testing.assert_frame_equal(pd.read_csv(study.OUT / "coherence.csv"), replay,
                                  check_exact=False, rtol=1e-8, atol=2e-8)
    assert replay.groupby("test").reversal.sum().to_dict() == dict(full=26, gap=0, held=190)
    assert not replay.below_known.any()
    # iid standard log components. E log T <= log 3 + 1/2 and the slope is 1/3.
    prior = moments(np.zeros((1, 3)), np.eye(3), np.eye(1))
    log_t = prior.project({3: np.exp(3.)}, [0])[0][0]
    assert log_t < np.log(3.) + 1.5 < 3.


def test_mixed_observation_change_of_variables():
    obs = {0: 75., 4: 20., 7: 4., 8: 61., 10: 5., 11: 6., 15: 9.}
    a = Allocation(obs)
    assert a.index == [0, 1, 2, 5, 3, 4, 7, 8, 6, 11]
    z = np.array([[0., 0., 1.], [5., 3., -1.]])
    x = a.logs(z)
    np.testing.assert_allclose(x[:, a.ratio] - x[:, a.pivot], z, atol=1.e-13)
    values = np.exp(x)
    for i, t in enumerate([75., 20., 61.]):
        np.testing.assert_allclose(values[:, np.array(a.index)//3 == i].sum(axis=1), t)
    np.testing.assert_allclose(values[:, [3, 6, 7, 9]], [[4., 5., 6., 9.]] * 2)
    for sample in x:
        for fields, columns in a.blocks:
            sub = a.jacobian(sample)[fields, columns]
            # First coordinate is log remaining sum. All shares shift equally.
            assert abs(np.linalg.det(np.column_stack((np.ones(len(sub)), sub)))) == pytest.approx(1.)
    with pytest.raises(ValueError, match="positive residual"):
        Allocation({0: 10., 2: 7., 3: 3.})


@pytest.mark.parametrize("student", [False, True])
def test_conditional_against_integration_over_thickness(student):
    # Independent 1D integration in physical W, with both lognormal density factors.
    mu = np.array([.7, -.3, 0., .1, .2, .3])
    c = np.kron([[1., .6], [.6, 1.]], np.diag([.8, 1.1, .7]))
    model = Conditional(mu, c, {0: 5., 3: 1.}, [1])

    def density(w):
        return np.exp(-.5*((np.log(w)-.7)**2/.8 + (np.log(4.-w)+.3)**2/1.1)) / (w*(4.-w))

    mass = quad(density, 0., 4.)[0]
    mean_w = quad(lambda w: np.log(w)*density(w), 0., 4.)[0] / mass
    expected = .1 + .6*(mean_w - .7)
    z = np.array([.34])
    assert check_grad(lambda u: model.objective(u)[0], lambda u: model.objective(u)[1], z) < 1.e-6
    proposal = model.proposal()
    sampled, fraction, peak = next(model.sequence(proposal, 20261219, block=16384, student=student))
    assert sampled[0, 1] == pytest.approx(expected, abs=.003)
    assert fraction > .2 and peak < .001
    assert logsumexp(sampled[0, 1:]) <= sampled[0, 0]


def test_known_components_and_sums_without_unobserved_ratios():
    model = Conditional(np.zeros(6), np.kron([[1., .5], [.5, 1.]], np.eye(3)),
                        {0: 7., 2: 2., 3: 1.}, [1])
    p = model.proposal()
    assert not len(p.mode)
    weights, result = model.draw(p, np.array([[0., 0., 0.], [1., -1., 1.]]))
    # Unnormalized log weights still contain the constant density of the known logs.
    np.testing.assert_allclose(weights, -.5 * np.log([4., 2., 1.]) @ np.log([4., 2., 1.]))
    np.testing.assert_allclose(result[0, 0, 1:], .5*np.log([4., 2., 1.]))
    assert np.exp(result[0, 0, 0]) == pytest.approx(3. + np.sqrt(2.))


def test_multivariate_t_density_ratio():
    mu = np.log([4., 3., 1., 6., 7., 2.])
    model = Conditional(mu, np.eye(6), {0: 10.}, [1])
    p = model.proposal()
    normal = np.array([[2., 3., 0., 0., 0.], [1., -2., 1., 0., 1.], [.1, .2, .3, .4, .5]])
    divisor = np.array([.84, 1.32, 1.01])
    logw, _ = model.draw(p, normal, divisor)
    z = p.mode + (normal[:, :2] / divisor[:, None]) @ p.scale.T
    log_proposal = multivariate_t.logpdf(z, loc=p.mode, shape=p.scale @ p.scale.T, df=8)
    expected = -np.array([model.objective(x)[0] for x in z]) - log_proposal
    np.testing.assert_allclose(logw-logw[0], expected-expected[0], atol=1e-11)


def test_gaussian_second_moment_failure_at_hidden_harbor():
    sites = study.sites()
    i = next(i for i, s in enumerate(sites) if s.name == "S82")
    held = [j for j, s in enumerate(sites) if s.name in study.GAP]
    omit = dict(study.folds(sites, 2.))[study.GAP]
    mu, c, k = study.components(sites, .5, 8.)
    for method in ("paired", "layers"):
        obs = study.training(sites, omit, "main", method)
        model = Conditional(mu.ravel(), np.kron(k, c), obs, held)
        a, p = model.allocation, model.proposal()
        x = a.logs(p.mode[None, :])[0]
        ids = [a.index.index(3*i+j) for j in range(3)]
        b = 1. - np.exp(x[ids[0]]) / obs[4*i]
        direction = np.array([-b, 1.-b, 1.-b])
        precision = model.precision[np.ix_(ids, ids)]
        assert direction @ precision @ direction > 3.4 * precision[0, 0]


def test_equal_ratio_start_can_be_an_antimode():
    t = 1. + 2.*np.exp(2.)
    model = Conditional(np.zeros(6), np.eye(6), {0: t, 3: 1.}, [1])
    value, grad = model.objective(np.array([0.]))
    assert abs(grad[0]) < 1.e-12 and model.objective(np.array([2.]))[0] < value
    with pytest.raises(ArithmeticError, match="positive curvature"):
        model.proposal()


def test_every_gaussian_proposal_has_a_diverging_weight_direction():
    sites = study.sites()
    mu, c, k = study.components(sites, .5, 8.)
    counts = []
    for held, omit in study.folds(sites, 2.):
        idx = [i for i, s in enumerate(sites) if s.name in held]
        for method in ("paired", "layers"):
            obs = study.training(sites, omit, "main", method)
            model = Conditional(mu.ravel(), np.kron(k, c), obs, idx)
            a, p = model.allocation, model.proposal()
            assert p.max_gradient < 1e-5 and p.mode_difference < 1e-5
            failures = 0
            for fields, columns in a.blocks:
                # Increase both missing log ratios at this site together.
                if columns.stop - columns.start != 2:
                    continue
                v = np.zeros_like(p.mode)
                v[columns] = 1.
                whitened = np.linalg.solve(p.scale, v)
                if whitened @ whitened > 2. * model.precision[fields.start, fields.start]:
                    failures += 1
            counts.append(failures)
    assert len(counts) == 66 and min(counts) >= 9


def test_complete_allocation_rosters_and_common_weight_scores():
    keys = ["method", "fold"]
    ref = pd.read_csv(study.OUT / "forecasts.csv")
    ref = ref.query("setting == 'main' and rho == .5 and method in ['paired', 'layers']")
    ref = ref.set_index(["method", "group", "site"]).sort_index()
    tables = {}
    for suffix in ("", "-gap", "-student"):
        status = pd.read_csv(study.OUT / f"integration{suffix}.csv")
        ok = ((status.change <= .01) & (status.spread <= .02) &
              (status.ess_fraction_min >= .02) & (status.weight_max < .01))
        assert (ok == status.passed).all()
        last = status.groupby(keys).last()
        table = pd.read_csv(study.OUT / f"allocation{suffix}.csv")
        rows = table.set_index(keys).passed
        assert set(rows.index) == set(last.index)
        assert (rows == last.passed.reindex(rows.index)).all()
        assert len(last) == (2 if suffix == "-gap" else 66)
        if suffix:
            assert rows.all()
        else:
            assert ((table.fold == "gap") == (table.passed == 0)).all()
        assert (table.fold == np.where(table.group == "gap", "gap", table.site)).all()
        log_parts = table[["log_W", "log_E", "log_H"]].values
        assert (logsumexp(log_parts, axis=1) <= table.log_T + 2.e-8).all()
        pred = np.select([table.group == "E", table.group == "H"], [table.log_E, table.log_H], table.log_T)
        err = pred - np.log(table.observed_cm)
        np.testing.assert_allclose(err, table.signed, atol=2.e-8)
        loss = np.where(table.group == "minimum", np.maximum(0., -err), abs(err))
        np.testing.assert_allclose(loss, table.loss, atol=2.e-8)
        tables[suffix] = table
    revised = pd.concat([tables[""].query("fold != 'gap'"), tables["-gap"]])
    for data in (revised, tables["-student"]):
        scores = data.set_index(ref.index.names).sort_index()
        assert scores.passed.all() and scores.index.equals(ref.index)
        np.testing.assert_allclose(scores.observed_cm, ref.observed_cm, atol=1e-8)
    first = revised.set_index(ref.index.names).sort_index()
    assert (scores.signed - first.signed).abs().max() < .02
    assert (scores.loss - first.loss).groupby(["method", "group"]).mean().abs().max() < .01
    contrast = scores.loss.unstack("method")
    delta = (contrast.layers - contrast.paired).groupby("group").mean()
    assert delta["measured"] == pytest.approx(-.02481, abs=.00001)
    assert delta["gap"] == pytest.approx(.05485, abs=.00001)


@pytest.mark.parametrize("method,expected", [
    ("paired", [207.5411, 383.4533, 233.3929, 43.5800]),
    ("layers", [181.8053, 361.7397, 221.1026, 43.6687]),
])
def test_package_replays_buffered_gap_and_separates_additive_means(method, expected):
    sites = study.sites()
    omitted = dict(study.folds(sites, 2.))[study.GAP]
    ids = [i for i, s in enumerate(sites) if s.name in study.GAP]
    assert tuple(sites[i].name for i in ids) == study.GAP
    obs = study.training(sites, omitted, "main", method)
    result = comparison.installed_forecast(sites, obs, ids)
    saved = pd.read_csv(study.OUT / "allocation-student.csv")
    log_totals = saved[(saved.method == method) & (saved.fold == "gap")].set_index("site").log_T
    np.testing.assert_allclose(result.mean_log_cm[:, 0], log_totals.loc[list(study.GAP)], atol=1.e-6, rtol=0.)
    np.testing.assert_allclose(result.mean_cm[:, 0], expected, atol=.001, rtol=0.)
    assert result.checks[-1].samples == 131072 and result.checks[-1].depth_passed


def test_installed_predictor_adds_mean_depths_and_matches_lognormal_solution():
    # At 10 km the prior medians are 100, 6 and 8. The measured remainder
    # is 25 - 5 - 4 = 16. Equal radius, opposite bearing.
    result = predict_layers([10., 10.], [0., 180.], [[25., None, 5., 4.], [None]*4])
    corr = .15 - .25 + .4*np.exp(-.5*(20/8)**2)
    mu = np.log([100., 6., 8.])
    mean = mu + corr*(np.log([16., 5., 4.])-mu)
    expected = np.exp(mean + .5*(1.-corr**2)*np.square([1.5, .65, .65]))
    assert result.target_indices.tolist() == [1]
    assert result.checks[-1].depth_passed and result.checks[-1].passed
    np.testing.assert_allclose(result.mean_cm[0], [expected.sum(), *expected], rtol=1e-12)
    np.testing.assert_allclose(result.mean_log_cm[0, 1:], mean, atol=.001)


def test_partially_resolved_sum_in_physical_coordinates():
    # Check integration over unknown shares, including the lognormal mean shift.
    mu, var = np.array([.7, -.3, 0.]), np.array([.8, 1.1, .7])
    result = predict_layers([15., 10.], [90., 90.], [[None]*4, [5., None, None, 1.]],
                            correlation=0., medians_cm=np.exp(mu), slopes=np.zeros(3), log_sd=np.sqrt(var))
    k = .4 + .4*np.exp(-.5*(5/8)**2)

    def density(w):
        return np.exp(-.5*((np.log(w)-.7)**2/.8 + (np.log(4.-w)+.3)**2/1.1)) / (w*(4.-w))

    def depth(w, j):
        return np.exp(mu[j] + k*(np.log([w, 4.-w, 1.][j])-mu[j]) + .5*(1.-k*k)*var[j])

    mass = quad(density, 0., 4.)[0]
    expected = [quad(lambda w: depth(w, j)*density(w), 0., 4.)[0] / mass for j in range(3)]
    assert result.target_indices.tolist() == [0]
    assert result.checks[-1].ratios == 1
    np.testing.assert_allclose(result.mean_cm[0], [sum(expected), *expected], rtol=.001)


@pytest.mark.parametrize("row", [[0., None, None, None], [3., 1., 1., 1.],
                                 [5., None, 4., 2.], [np.inf, None, None, None], [None]*4])
def test_public_model_rejects_incompatible_or_empty_evidence(row):
    with pytest.raises(ValueError):
        predict_layers([1., 2.], [0., 90.], [row, [None]*4])


def test_public_model_rejects_duplicate_positions_and_singular_coupling():
    readings = [[None, None, None, 2.], [None]*4]
    with pytest.raises(ValueError, match="position"):
        predict_layers([5., 5.], [0., 360.], readings)
    with pytest.raises(ValueError, match="correlation"):
        predict_layers([5., 5.], [0., 180.], readings, correlation=1.)


def test_unstable_depths_do_not_silently_inherit_log_precision(monkeypatch):
    def unstable_depth(self, proposal, seed, block=8192, *, student=False, include_depth=False):
        assert student and include_depth
        while True:
            yield np.array([[1.5, 0., 0., 0.]]), .5, .001, np.ones((1, 3)) * (seed % 2)

    monkeypatch.setattr(Conditional, "sequence", unstable_depth)
    result = predict_layers([1., 2.], [0., 90.], [[None, None, 1., None], [None]*4])
    assert result.mean_cm is None and result.checks[-1].passed
    assert not result.checks[-1].depth_passed


def test_uncertain_log_prediction_fails_closed(monkeypatch):
    def concentrated(self, proposal, seed, block=8192, *, student=False, include_depth=False):
        while True:
            yield np.array([[1.5, 0., 0., 0.]]), .001, .25, np.ones((1, 3))

    monkeypatch.setattr(Conditional, "sequence", concentrated)
    with pytest.raises(ArithmeticError, match="Unresolved"):
        predict_layers([1., 2.], [0., 90.], [[None, None, 1., None], [None]*4])
