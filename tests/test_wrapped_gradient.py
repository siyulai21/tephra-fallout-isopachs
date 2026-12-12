"""Source-gradient limits, conditioning, predictive scatter and replay."""

from dataclasses import replace

import numpy as np
import pytest

from src.empirical_isopach.models.wrapped_angular.geometry import (
    Continuation, DEFAULT_CONTINUATION, SOURCE_GRADIENT, basis, gradient_support, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.packet import protocol, read, write
from src.empirical_isopach.models.wrapped_angular.regional import extra_bed_variance
from src.empirical_isopach.core.observations import Observations


CROSS = np.array([[4., 0.], [-4., 0.], [0., 4.], [0., -4.]])
ROTATION = np.array([[.6, .8], [-.8, .6]])


def test_gradient_uses_directions_once_and_only_near_the_source():
    g = gradient_support(CROSS)
    assert 0 < g < 1
    assert gradient_support(CROSS[:2]) == 0
    assert gradient_support(CROSS * 3) == 0
    assert gradient_support(np.array([[3., 0.], [5., 0.], [9., 0.], [-6., 0.]])) == 0
    assert gradient_support(np.vstack([CROSS[::-1], CROSS[1:], CROSS * 4])) == pytest.approx(g)
    assert gradient_support(CROSS @ ROTATION) == pytest.approx(g)
    assert Continuation.from_training(SOURCE_GRADIENT, CROSS * [2., .5], 2.).gradient == pytest.approx(g)
    with pytest.raises(ValueError, match="gradient"):
        Continuation("original", gradient=g)
    with pytest.raises(ValueError, match="gradient"):
        Continuation(SOURCE_GRADIENT, upwind_variance=(.5,) * 16, gradient=np.nan)


def test_directional_increment_has_finite_range_and_no_singularities():
    proposed = Continuation.from_training(SOURCE_GRADIENT, CROSS, 1.)
    old = Continuation.from_training(DEFAULT_CONTINUATION, CROSS, 1.)
    x = np.vstack([CROSS, [0., 0.], [0., 2 * 6371.007180918], [0., 1200.]])
    np.testing.assert_array_equal(proposed.log_shape_prior, old.log_shape_prior)
    np.testing.assert_array_equal(transported_mean(x, 1., 192., proposed), transported_mean(x, 1., 192., old))
    z = basis(x, 1., 192., 1., 1., continuation=proposed)
    np.testing.assert_allclose(z[:, :-2], basis(x, 1., 192., 1., 1., continuation=old))
    tilt = z[:, -2:]
    assert np.all(tilt[4:6] == 0)
    assert np.linalg.norm(tilt[6]) < .03 * np.linalg.norm(tilt[0])
    assert np.allclose(tilt[1], -tilt[0]) and tilt[1, 0] < 0
    rotated = basis(x[:4] @ ROTATION, 1., 3., 2., 2., continuation=proposed)[:, -2:]
    np.testing.assert_allclose(rotated, tilt[:4] @ ROTATION, atol=1.e-13)
    np.testing.assert_allclose(extra_bed_variance(np.array([[0., 0.], [12., 0.], [100., 0.]])), [3., 0., 0.])


def test_joint_likelihood_and_new_bed_variance(tmp_path, monkeypatch):
    # Restrict the finite library in this algebra test, retaining independent
    # and spatially correlated preservation processes and a known error.
    from src.empirical_isopach.models.wrapped_angular import regional
    monkeypatch.setattr(regional, "SCALES", (48.,))
    monkeypatch.setattr(regional, "NOISES", (.55,))
    monkeypatch.setattr(regional, "GEOMETRIES", ((1., 1.),))
    monkeypatch.setattr(regional, "ARCHIVES", ((0., 1., .5), (.5, 30., .5)))
    xy = np.vstack([CROSS, CROSS * 6])
    data = Observations(
        xy=xy, log_value=np.log([300., 20., 100., 90., 5., 2., 3., 4.]),
        log_sd=np.full(len(xy), .13), censored=np.zeros(len(xy), bool),
        row_ids=np.arange(2, 2 + len(xy)),
    )
    target = replace(data, xy=xy * 2)
    dep, posterior, rows, diag = fit(data, 0., target=target, continuation=SOURCE_GRADIENT)
    np.testing.assert_array_equal(posterior.data.log_sd, data.log_sd)
    assert diag["gradient_support"] == pytest.approx(dep.regional.continuation.gradient)
    assert diag["gradient_support"] != pytest.approx(gradient_support(target.xy))
    # Check the full conditional of an independent new bed against dense
    # Gaussian conditioning, including the cross-site Matérn contribution.
    law = posterior.distribution(target.xy, True, target.log_sd)
    d = posterior.data
    metric = [1 / posterior.axis, posterior.axis]
    physical = np.vstack([d.xy, target.xy]) * metric
    n = len(d.xy)
    for gid, (index, shapes, *_) in posterior.geometry.items():
        g = posterior.groups[gid]
        b = basis(physical, 1., g.scale, g.amplitude, g.power, continuation=posterior.continuation)
        mu = transported_mean(physical, 1., g.scale, posterior.continuation)[shapes]
        covariance = b @ b.T + g.noise**2 * g.fraction * regional.local_kernel(physical, physical, g.length)
        covariance += np.diag(.13**2 + g.noise**2 * (1 - g.fraction + extra_bed_variance(physical)))
        cross = covariance[:n, n:]
        operator = np.linalg.solve(covariance[:n, :n] + np.eye(n) * 1e-9, cross)
        np.testing.assert_allclose(law.means[index], mu[:, n:] + (d.log_value - mu[:, :n]) @ operator, atol=1e-9)
        var = np.diag(covariance[n:, n:] - cross.T @ operator)
        np.testing.assert_allclose(law.variances[index], np.broadcast_to(var, law.means[index].shape), atol=1e-9)
    np.testing.assert_allclose(rows["log_score"], law.score(target))
    meta = dict(input_sha256="test", vent_lonlat=[0., 0.])
    packet = tmp_path / "posterior.npz"
    write(packet, dep, meta)
    replay = read(packet, meta)
    assert protocol(SOURCE_GRADIENT) != protocol(DEFAULT_CONTINUATION)
    np.testing.assert_allclose(replay.quantiles(xy), dep.quantiles(xy))
    np.testing.assert_allclose(replay.draws(xy), dep.draws(xy))
    # With no station in the source window the fitted fields, likelihoods
    # and predictions for distant observations reduce to the existing model.
    far = data.subset(np.arange(n) >= 4)
    a, b = [fit(far, 0., continuation=m) for m in (DEFAULT_CONTINUATION, SOURCE_GRADIENT)]
    np.testing.assert_array_equal(a[2]["log_score"], b[2]["log_score"])
    np.testing.assert_array_equal(a[0].draws(xy), b[0].draws(xy))
    np.testing.assert_array_equal(a[0].quantiles(xy), b[0].quantiles(xy))
