"""Exercise the fresh paired sampler, exact checks and deterministic reuse without real data."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks.wrapped_angular import calibration_envelope_cache as cache
from benchmarks.wrapped_angular import calibration_marginal_sampling as sampling
from benchmarks.wrapped_angular.calibration_marginal_gaussian import Conditional
from benchmarks.wrapped_angular.calibration_marginal_ratio import SEED, limits
from benchmarks.wrapped_angular.calibration_marginal_sites import SHAPE
from benchmarks.wrapped_angular.calibration_tilt import proposal


def test_ordered_pcg_streams_cover_every_bin_and_resume_at_event_variates(monkeypatch):
    n = 256
    monkeypatch.setattr(sampling, "PAIRS", n)
    masses = np.log([.31, .17, .52])
    streams, ids = sampling.components(masses, 7)
    for i, rng in enumerate(streams):
        reference = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, 7, i])))
        x = (np.arange(n)+reference.random(n))/n
        np.testing.assert_array_equal(ids[i], np.searchsorted([.31, .48, 1.], x))
        np.testing.assert_array_equal(rng.random(15), reference.random(15))
    _, repeat = sampling.components(masses, 7)
    np.testing.assert_array_equal(ids, repeat)


def reduced(monkeypatch, with_bound):
    monkeypatch.setattr(sampling, "GROUPS", 2)
    monkeypatch.setattr(sampling, "SHAPE_COUNT", 3)
    monkeypatch.setattr(sampling, "PAIRS", 1024)
    means = np.array([-.5, .1, .6, 1., -.6, 1.5])[:, None]*np.ones((1, SHAPE[0]))
    weights = np.array([.1, .05, .2, .3, .35-1.e-10, 1.e-10])
    q = np.tile(np.linspace(-1., 2., SHAPE[1]), (SHAPE[0], 1))
    a, b = -.6, 1.2
    var = .4
    data = SimpleNamespace(censored=np.array([with_bound]))
    data.canonical = lambda: data

    def mock(*args):
        for i in range(2):
            mu = means.reshape(2, 3, SHAPE[0])[i]
            yield i, Conditional(np.zeros(3), mu, np.full(SHAPE[0], var), np.zeros((1, SHAPE[0])),
                                 np.zeros((3, 1)), np.ones((1, 1)), np.arange(1), np.array([a]), np.array([b]))

    panels = [proposal(np.full((3, 1), a), np.full((3, 1), b), np.zeros((1, 1))) for _ in range(2)]
    monkeypatch.setattr(sampling, "groups", mock)
    reference = ndtr((q-means[..., None])/np.sqrt(var))
    return weights, q, reference, panels, data


def test_paired_samples_include_known_one_event_law_and_deterministic_control(monkeypatch):
    w, cuts, ref, panels, data = reduced(monkeypatch, True)
    args = 1, "askja-1875", data, None, None, None, np.log(w), panels, cuts
    arrays, details = sampling.bounded(*args)
    _, lower, upper = limits(arrays)
    truth = np.einsum("i,ijk->jk", w, ref)
    assert ((lower <= truth) & (truth <= upper)).all()
    assert details["quadrature_omitted"] <= 1.e-10
    np.testing.assert_allclose(arrays["quadrature"][-1], truth, atol=1.e-10, rtol=0.)
    assert details["ratio_error"] == 0. and details["event_error"] == 0.
    other, report = sampling.bounded(*args)
    assert details == report
    for key, values in arrays.items():
        np.testing.assert_array_equal(values, other[key])


def test_deterministic_point_restriction_controls_probability_error(monkeypatch):
    w, cuts, ref, _, data = reduced(monkeypatch, False)
    sample, details = sampling.point(data, None, None, None, np.log(w), cuts,
                                     {"fit": {"refined": 6, "retained": 5}})
    full, retained = sample["point_cdf"]
    np.testing.assert_allclose(full, np.einsum("i,ijk->jk", w, ref))
    np.testing.assert_allclose(retained, np.einsum("i,ijk->jk", w[:-1]/w[:-1].sum(), ref[:-1]))
    assert details["omitted"] == pytest.approx(1.e-10)
    assert np.max(np.abs(full-retained)) <= details["omitted"]+1.e-12


def test_reusable_envelopes_exclude_random_inputs_and_reject_changed_receipts(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "TOTAL", 3)
    monkeypatch.setattr(cache, "protocol", lambda: {"test": 1})
    values = np.array([-100., -np.inf, -1.e4])
    args = tmp_path, "demo", {"hash": "a"}, "fixed"
    cache.retain(*args, values)
    cache.retain(*args, values)
    np.testing.assert_array_equal(cache.restore(*args), values)
    with pytest.raises(ValueError, match="Non-repeatable"):
        cache.retain(*args, values+1.)
    with pytest.raises(ValueError, match="Incompatible"):
        cache.restore(*args[:-1], "other")
    np.save(tmp_path/"demo.npy", values+1.)
    with pytest.raises(ValueError, match="Incompatible"):
        cache.restore(*args)
