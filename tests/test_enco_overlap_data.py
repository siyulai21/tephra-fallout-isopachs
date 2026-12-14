"""Manufactured identities and source checks for the overlap comparison."""

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.wrapped_angular import enco_overlap_data as data
from benchmarks.wrapped_angular import enco_overlap_study as study
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations


def manufactured(censored):
    bound = [0, 0, 1, 1] if censored else [0]*4
    d = Observations(
        [[0., 5.], [2., 3.], [10., 25.], [-3., -1.]], [.2, .5, -.1, 1.], bound,
        [.05, .1, .2, 0.], [0, 1, 2, 3], [0, 0, 0, 1] if censored else None,
        [np.nan, np.nan, np.nan, 1.4] if censored else None,
    ).canonical()
    domain = EarthDomain.wgs84(18.)
    old = data.geo.Continuation(data.geo.CROSSWIND_POLAR, 3.5, (.3,)*16)
    laws = (old, replace(old, mode=data.geo.NORMALIZED_TRANSPORT))
    groups = [next(data.grouped(d, domain, law)) for law in laws]
    models = [next(data.groups_for(d, domain.axis_scale, law)) for law in laws]
    return d, laws, groups, models


@pytest.mark.parametrize("bounded", [True, False])
def test_point_and_joint_identities(bounded):
    d, laws, groups, models = manufactured(bounded)
    p, q = groups
    shifts, check = data.identities(p, q, *models)
    assert np.all(shifts >= 0.) and shifts.max() > 0. and shifts.min() == 0.
    assert check["covariance_error"] == 0.
    for law, group, model in zip(laws, groups, models, strict=True):
        log, info = data.reference(d, law, group, model)
        assert log.shape == (882, 6)
        assert info["point_error"] < 1.e-7
        if bounded:
            assert (log[:, 0] >= log[:, 4]).all()
        else:
            assert (log == log[:, :1]).all()
    with pytest.raises(ArithmeticError):
        data.identities(p, replace(q, b=q.b+1.), *models)
    if bounded:
        with pytest.raises(ArithmeticError):
            data.identities(p, replace(q, mu=q.mu+.001), *models)


def mock_packet(g, readings):
    j = np.array([0, 2, 5])
    z = np.linalg.solve(g.H, (readings-g.mu[j]).T).T
    stored = SimpleNamespace(design=g.design, shape=j, index=np.arange(len(j)),
                             covariance=g.C-g.T.T@g.T, beta=g.b[j]+z@g.T)
    return SimpleNamespace(groups=[stored])


def test_match_feasibility_and_uniqueness():
    p = manufactured(True)[2][0]
    packet = mock_packet(p, p.hi-.1)
    assignment = np.full((3, 2), -1)
    result = data.match(packet, 2, p, assignment)
    assert result["slots"] == 3
    np.testing.assert_array_equal(assignment, [[2, 0], [2, 2], [2, 5]])
    with pytest.raises(ValueError, match="Ambiguous"):
        data.match(packet, 3, p, assignment)
    assignment.fill(-1)
    with pytest.raises(ArithmeticError, match="Infeasible"):
        data.match(mock_packet(p, p.hi+1.), 2, p, assignment)


def test_ratio_denominators():
    values = np.array([[[[1., .2, .7, .3, .6, .5]]], [[[2., .6, .8, .65, .75, .7]]]])
    result = study.ratios(np.log(values), data.LOW256, data.HIGH256)
    assert np.exp(result["p_log_event_order128"]) == pytest.approx(.5)
    assert np.exp(result["q_log_event_order128"]) == pytest.approx(.35)
    assert np.exp(result["log_ratio_low"]) == pytest.approx(.65/.6)
    assert np.exp(result["log_ratio_high"]) == pytest.approx(.75/.3)
    assert np.exp(result["log_ratio_order128"]) == pytest.approx(.7/.5)


def test_registered_labels_and_controls():
    for path, digest in study.HISTORY.items():
        assert sha256((study.STUDIES/path).read_bytes()).hexdigest() == digest
    for slug in study.SURVEYS:
        source, target = study.frozen(slug)
        assert np.all(source > 0.) and np.all(source <= 1.)
        assert np.all(target >= 0.) and (np.any(target > 0.) == (slug == study.SLUG))
