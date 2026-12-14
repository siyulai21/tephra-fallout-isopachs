"""Local direction, reduction to the archived basis, conditioning and replay."""

from dataclasses import replace

import numpy as np
import pytest

from src.empirical_isopach.models.wrapped_angular.geometry import (
    Continuation, CROSSWIND_POLAR, LOCAL_DIRECTION, basis, directional_support, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.packet import effective_mode, protocol, read, write
from src.empirical_isopach.core.observations import Observations


ANGLE = np.arange(16) * (2 * np.pi / 16)
CROSS = 4. * np.column_stack((np.cos(ANGLE), np.sin(ANGLE)))
ROTATION = np.array([[.6, .8], [-.8, .6]])


def test_all_site_packet_identifies_effective_mode_for_each_training_set():
    assert effective_mode(CROSS, 28.) == LOCAL_DIRECTION
    for sites in (CROSS[::4], CROSS * 5):
        assert effective_mode(sites, 28.) == CROSSWIND_POLAR
        assert protocol(effective_mode(sites, 28.)) != protocol(LOCAL_DIRECTION)
        for requested in ("normalized-transport", "tapered-advection", CROSSWIND_POLAR):
            assert effective_mode(sites, 28., requested) == requested


def test_support_uses_directions_once_and_only_near_the_source():
    g = directional_support(CROSS)
    info = 8 * (4 / 5)**2 * (1 - (4 / 12)**2)**2
    assert g == pytest.approx(2 * info / (info + 2) - 1)
    assert directional_support(CROSS[::4]) == 0
    values = [directional_support(CROSS[:i]) for i in range(1, len(CROSS)+1)]
    assert np.all(np.diff(values) >= -1.e-14)
    assert directional_support(CROSS[:2]) == 0
    assert directional_support(CROSS * 3) == 0
    assert directional_support(np.array([[3., 0.], [5., 0.], [9., 0.], [-6., 0.]])) == 0
    assert directional_support(np.vstack([CROSS[::-1], CROSS[1:], CROSS * 4])) == pytest.approx(g)
    assert directional_support(CROSS @ ROTATION) == pytest.approx(g)
    assert Continuation.from_training(LOCAL_DIRECTION, CROSS * [2., .5], 2.).support == pytest.approx(g)
    with pytest.raises(ValueError, match="support"):
        Continuation("original", support=g)
    with pytest.raises(ValueError, match="support"):
        Continuation(LOCAL_DIRECTION, upwind_variance=(.5,) * 16, support=np.nan)


def test_directional_increment_has_finite_range_and_no_singularities():
    proposed = Continuation.from_training(LOCAL_DIRECTION, CROSS, 1.)
    old = Continuation.from_training(CROSSWIND_POLAR, CROSS, 1.)
    x = np.vstack([CROSS, [0., 0.], [0., 2 * 6371.007180918], [0., 1200.]])
    np.testing.assert_array_equal(proposed.log_shape_prior, old.log_shape_prior)
    np.testing.assert_array_equal(transported_mean(x, 1., 192., proposed), transported_mean(x, 1., 192., old))
    z = basis(x, 1., 192., 1., 1., continuation=proposed)
    np.testing.assert_allclose(z[:, :-6], basis(x, 1., 192., 1., 1., continuation=old))
    local = z[:, -6:]
    np.testing.assert_array_equal(local[-3:-1], 0.)
    assert np.linalg.norm(local[-1]) < .001 * np.linalg.norm(local[0])
    # Rotating the survey and evaluation locations leaves the Gram matrix unchanged.
    turned = basis(x @ ROTATION, 1., 192., 1., 1., continuation=proposed)[:, -6:]
    np.testing.assert_allclose(turned @ turned.T, local @ local.T, atol=1.e-13)
    np.testing.assert_array_equal(basis(x, 1., 3., 1., 1., continuation=proposed)[:, -6:], 0.)


def test_joint_likelihood_and_packet_replay(tmp_path, monkeypatch):
    # Restrict the finite library in this algebra test, retaining independent
    # and spatially correlated preservation processes and a known error.
    from src.empirical_isopach.models.wrapped_angular import regional
    monkeypatch.setattr(regional, "SCALES", (48.,))
    monkeypatch.setattr(regional, "NOISES", (.55,))
    monkeypatch.setattr(regional, "GEOMETRIES", ((1., 1.),))
    monkeypatch.setattr(regional, "ARCHIVES", ((0., 1., .5), (.5, 30., .5)))
    xy = np.vstack([CROSS, CROSS[::4] * 6])
    data = Observations(
        xy=xy, log_value=np.log(np.r_[100 + 60 * np.cos(ANGLE), 5., 2., 3., 4.]),
        log_sd=np.full(len(xy), .13), censored=np.zeros(len(xy), bool),
        row_ids=np.arange(2, 2 + len(xy)),
    )
    target = replace(data, xy=xy * 2)
    dep, posterior, rows, diag = fit(data, 0., target=target, continuation=LOCAL_DIRECTION)
    np.testing.assert_array_equal(posterior.data.log_sd, data.log_sd)
    assert diag["directional_support"] == pytest.approx(dep.regional.continuation.support)
    assert diag["directional_support"] != pytest.approx(directional_support(target.xy))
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
        covariance += np.eye(len(physical)) * (.13**2 + g.noise**2 * (1 - g.fraction))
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
    assert protocol(LOCAL_DIRECTION) != protocol(CROSSWIND_POLAR)
    assert replay.regional.continuation == dep.regional.continuation
    np.testing.assert_allclose(replay.quantiles(xy), dep.quantiles(xy))
    np.testing.assert_allclose(replay.draws(xy), dep.draws(xy))
    # With no station in the source window the fitted fields, likelihoods
    # and predictions for distant observations reduce to the existing model.
    far = data.subset(np.arange(n) >= len(CROSS))
    a, b = [fit(far, 0., continuation=m) for m in (CROSSWIND_POLAR, LOCAL_DIRECTION)]
    np.testing.assert_array_equal(a[2]["log_score"], b[2]["log_score"])
    np.testing.assert_array_equal(a[0].draws(xy), b[0].draws(xy))
    np.testing.assert_array_equal(a[0].quantiles(xy), b[0].quantiles(xy))
