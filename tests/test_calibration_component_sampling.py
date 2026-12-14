"""Stream identity, paired-bin accounting and route isolation in a small mixed survey."""

import numpy as np
import pytest
from scipy.special import logsumexp

from benchmarks.wrapped_angular import calibration_component_gaussian as gaussian
from benchmarks.wrapped_angular import calibration_component_precision as precision
from benchmarks.wrapped_angular import calibration_component_sampling as sampling


def proposals(i, route):
    k = np.array([[1., .3, .1], [.3, 1., -.2], [.1, -.2, 1.]])
    h = np.array([[.1, -.1], [.3, .2], [.4, .5]])
    origin = sampling.node(i if route else 32)
    for shift in (0., .7):
        law = gaussian.condition(np.array([.4]), np.array([1.]), np.array([[.2], [.8]])+shift,
                                 np.array([[.1, .2], [.2, .3]]), np.array([[-.2, 2.], [.6, 1.4]]),
                                 k, h, np.ones(2), np.log([.24, .26]), origin)
        yield gaussian.prepare(law, np.array([-np.inf, -.6]), np.array([.5, .8]),
                               np.array([3, 5]), not route)


def test_independent_streams_and_regrouping():
    for route, i in ((0, 1), (0, 31), (0, 63), (1, 0), (1, 32), (1, 64)):
        for k in (0, 1):
            for role in (0, 1):
                raw = np.random.default_rng([14182731, route, i, k, role]).random(6)
                assert np.array_equal(sampling.stream(route, i, k, role).random(6), raw)
        groups = list(proposals(i, route))
        t = np.array([.7, -1.])
        a, first, count = sampling.sample(groups, t, route, i, pairs=128, block=32, batch=64)
        b, second, totals = sampling.sample(groups, t, route, i, pairs=128, block=32, batch=11)
        np.testing.assert_allclose(a, b, atol=1.e-11, rtol=0.)
        assert first["sampled_labels_sha256"] == second["sampled_labels_sha256"]
        assert np.array_equal(count, totals) and count.sum() == 256 and count.shape == (4,)
        normalizer = logsumexp([g.log_weights(sampling.node(i)) for g in groups])
        assert abs(first["log_normalizer"]-normalizer) < 1.e-12
        assert first["max_log_ratio"] <= 0.
        assert np.isfinite(precision.invert(a).estimate).all()


def test_lost_route_and_empty_interval():
    for bad in ((0, 65, 1, 0), (1, 1, 0, 0), (0, 63, 2, 1), (0, 64, 1, 2)):
        with pytest.raises(ValueError):
            sampling.stream(*bad)
    cdf = np.array([0., 0., .5, .5, 1., 1.])
    x = sampling.labels(cdf, 1, 32, 0, 8)
    assert list(x) == [2]*4+[4]*4
    with pytest.raises(ValueError):
        sampling.sample(list(proposals(0, 1)), np.ones(2), 0, 0, pairs=8, block=4)


def test_direct_and_inflated_evidence_overlap():
    for i in (0, 32, 64):
        results = []
        for route in (0, 1):
            values, checks, _ = sampling.sample(list(proposals(i, route)), np.array([-.1, .3]), route, i,
                                                pairs=8192, block=256)
            _, z, p, _ = precision.adjusted(values, checks["log_normalizer"])
            results.append(np.vstack([z, p]))
        a, b = results
        assert np.all(np.maximum(a[:, 0], b[:, 0]) <= np.minimum(a[:, 1], b[:, 1]))
