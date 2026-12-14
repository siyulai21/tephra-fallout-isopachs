"""Independent covariance, endpoint and input tests before the two-survey study."""
from hashlib import sha256

import numpy as np
import pytest
from scipy.special import logsumexp

from benchmarks.wrapped_angular import enco_moment_study as worker
from benchmarks.wrapped_angular.enco_moment_data import DESIGN, STUDIES, intercept
from benchmarks.wrapped_angular.enco_overlap import TOL, LOG_TOL


@pytest.mark.parametrize("n", [1, 8, 16])
@pytest.mark.parametrize("fraction", [0., .5])
def test_independent_log_amplitude_with_repeated_rows(n, fraction):
    # Equal, fully repeated design rows. Their column-scaled basis is
    # annihilated from the conditional likelihood except the intercept.
    b = np.tile([4., 2., 1., -.2], (n, 1))
    eps = np.eye(n)*(.75**2*(1.-fraction)+1.e-9)
    common = .75**2*fraction
    sigma = eps+common
    c = np.eye(4)-b.T@np.linalg.solve(b@b.T+sigma, b)
    out = intercept(c, sigma)
    expected = 1./(1./16.+1./(eps[0, 0]/n+common))
    assert out["coefficient"] == pytest.approx(expected, abs=1.e-11)
    assert out["observation"] == pytest.approx(expected, abs=1.e-11)
    assert out["sigma"]**2 == pytest.approx(expected, abs=1.e-11)
    assert 16.*c[0, 0] > expected
    if fraction and n > 1:
        with pytest.raises(ArithmeticError):
            intercept(c, np.diag(np.diag(sigma)))


def test_reject_unmatched_or_impossible_covariance():
    with pytest.raises(ArithmeticError):
        intercept(np.eye(2), np.eye(2))
    with pytest.raises(ValueError):
        intercept(np.array([[1., .5], [0., 1.]]), np.eye(2))
    with pytest.raises(np.linalg.LinAlgError):
        intercept(np.eye(2), np.full((2, 2), 1.))


def test_registered_protocol():
    # The worker checks the imported source tree separately. A future
    # production revision leaves the static study and its record intact.
    assert sha256((STUDIES/"enco-moment-transfer/design.md").read_bytes()).hexdigest() == DESIGN


@pytest.mark.parametrize("adverse", [False, True])
def test_shared_label_denominators_and_aggregate(adverse):
    # The conditional volume numerators do not include the bounded event.
    # The lower denominator must include it, with label-specific probabilities.
    p, q = np.log([.4, .6]), np.log([.15, .85])
    logs = np.stack([p, q])[:, None, :, None]+np.log([.1, .8])[None, None, :, None]
    logs = np.concatenate([logs, logs+np.log(1.1)], axis=3)
    top = (q+np.log([.04, .02]))[None]
    sigma = np.array([[.1]])
    shifts = np.array([[0., .6]])
    args = worker.parameters(logs, top, sigma, shifts, 0, 1, adverse)
    P, Q, moment, join, movement, mean = args
    bump = 2.*LOG_TOL*adverse
    expected = np.array([.4, .025])
    np.testing.assert_allclose(moment[0], np.log(expected)+bump)
    np.testing.assert_allclose(join.sigma, sigma-TOL*adverse)
    np.testing.assert_allclose(movement, shifts.ravel()+TOL*adverse)
    assert np.exp(mean-bump) == pytest.approx((.15*.04+.85*.02)/(.15*.1+.85*.8))
    assert np.exp(Q.high[0]) == pytest.approx(.15*.11/(.15*.1+.85*.8)*np.exp(bump))
    assert np.exp(P.low[1]) == pytest.approx(.6*.8/(.4*.11+.6*.88)*np.exp(-bump))
    assert logsumexp(Q.low) <= 0. <= logsumexp(Q.high)
    previous = dict(threshold_km3=1., p_previous=.4, p_floor=.001, q_previous=.08, q_floor=.001)
    outcome, rows, attempts = worker.threshold(previous, *args, adverse)
    assert len(rows) == 3 and len(attempts) == 12
    assert outcome["p_upper"] <= min(outcome["p_previous"], rows[-1]["p_decision"])
    assert outcome["q_upper"] <= outcome["global_markov"]+TOL
    assert outcome["p_unrefined"] >= outcome["p_upper"]-1.e-13
    assert rows[0]["r"] == pytest.approx(np.exp(mean))
    assert rows[2]["p_direct"] <= rows[1]["p_direct"] <= rows[0]["p_direct"]
    assert rows[2]["q_direct"] <= rows[1]["q_direct"] <= rows[0]["q_direct"]


def test_cutoff_requires_strict_separation():
    assert worker.cutoff(.025, .1) == worker.cutoff(.01, .025) == "unresolved"
    assert worker.cutoff(.026, .4) == "above"
    assert worker.cutoff(.01, .024) == "at most"
    with pytest.raises(ArithmeticError):
        worker.cutoff(.1, .09)
