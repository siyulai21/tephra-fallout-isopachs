"""Identities, conditional integration and saved diagnostics for the three-field study."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.optimize import check_grad
from scipy.special import logsumexp

from benchmarks import novarupta_coherence as diagnostic
from benchmarks import novarupta_triplet as study
from benchmarks.phase_allocation import Allocation, Conditional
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


def test_conditional_against_integration_over_thickness():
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
    sampled, fraction, peak = next(model.sequence(proposal, 20261219, block=16384))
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
