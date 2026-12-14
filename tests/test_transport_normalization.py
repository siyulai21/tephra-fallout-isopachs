"""Check the planar normalization independently of the spherical fit and replay."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import i0e

from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular import regional
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.geometry import (
    Continuation, LOCAL_DIRECTION, NORMALIZED_TRANSPORT, SCALES, SHAPES,
    TAPERED_ADVECTION, log_planar_amplification, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.packet import protocol, read, write


CANDIDATES = (NORMALIZED_TRANSPORT, TAPERED_ADVECTION)


@pytest.mark.parametrize("s,reach,e", [(3., 1e4, 0.), (12., 100., .6), (48., 30., .9),
                                        (192., 30., .98), (192., 1e4, .98)])
def test_amplification_by_independent_planar_integral(s, reach, e):
    # Angle integration gives I0(alpha * e * r). Integrate in u = q/s - 1,
    # dividing by the closed-form integral at zero drift and fixed alpha.
    a = s / (reach * (1 - e))
    offset = log_planar_amplification(s, reach, e)

    def integrand(u):
        z = a * e * np.sqrt(u * (2. + u))
        return (1 + a * (1 + u)) / (1 + u)**2 * i0e(z) * np.exp(z - a * u - offset)

    ratio, error = quad(integrand, 0., np.inf, epsabs=2.e-10, epsrel=2.e-10)
    assert error < 3.e-9
    assert ratio == pytest.approx(1., abs=3.e-9)


@pytest.mark.parametrize("s", SCALES)
def test_shapes_over_the_whole_disk(s):
    r = np.r_[0., np.geomspace(.01, 10000., 45), 2 * 6371.007180918]
    xy = np.column_stack((np.zeros_like(r), r))
    old = Continuation.from_training(LOCAL_DIRECTION, xy, 1.)
    release = transported_mean(xy, 1., s, old)
    L, e, angle = np.array(SHAPES).T
    q = np.hypot(s, r)
    D = log_planar_amplification(s, L, e)
    for mode in CANDIDATES:
        c = Continuation.from_training(mode, xy, 1.)
        assert c.support == 0. and c.mode == mode
        np.testing.assert_array_equal(c.log_shape_prior, old.log_shape_prior)
        new = transported_mean(xy, 1., s, c)
        assert np.isfinite(new).all()
        assert np.all(new <= np.log(100.) - 2 * np.log(q / s) + 1.e-12)
        isotropic = np.tile(e == 0., 3)
        np.testing.assert_array_equal(new[isotropic], release[isotropic])
        if mode == NORMALIZED_TRANSPORT:
            np.testing.assert_allclose(new, release - np.tile(D, 3)[:, None], atol=1.e-11)
        else:
            # Directly recompute the full undiluted block independent of the
            # implementation. This ray is sampled upwind of every shape too.
            az = np.arange(16) * 2 * np.pi / 16
            survey = np.column_stack((np.sin(az), np.cos(az))) * 50.
            c = Continuation(mode, upwind_variance=(0.,) * 16)
            assert Continuation.from_training(mode, survey, 1.).support == 0.
            adv = np.cos(angle)[:, None] * r * np.sqrt(1 - (r / r[-1])**2)
            alpha = 1. / (L[:, None] * (1. - e[:, None]))
            expected = (np.log(100.) + np.log((1 + alpha * q) / (1 + alpha * s))
                        - 3 * np.log(q / s) - alpha * (q - s) * (1 - e[:, None] * adv / q))
            np.testing.assert_allclose(transported_mean(xy, 1., s, c)[:len(e)], expected, atol=1.e-11)


@pytest.mark.parametrize("distance", [5., 25.])
@pytest.mark.parametrize("mode", CANDIDATES)
def test_candidate_posterior_identity_and_replay(monkeypatch, tmp_path, distance, mode):
    monkeypatch.setattr(regional, "SCALES", (48.,))
    monkeypatch.setattr(regional, "NOISES", (.55,))
    monkeypatch.setattr(regional, "GEOMETRIES", ((1., 1.),))
    monkeypatch.setattr(regional, "ARCHIVES", ((0., 1., 1.),))
    a = np.arange(16) * np.pi / 8
    data = Observations(
        xy=distance * np.column_stack((np.cos(a), np.sin(a))),
        log_value=2. + np.cos(a), log_sd=np.zeros(len(a)),
        censored=np.zeros(len(a), bool), row_ids=np.arange(2, 2 + len(a)),
    )
    dep, post, _, diag = fit(data, 0., continuation=mode)
    assert (diag["directional_support"] > 0.) == (distance == 5.)
    assert diag["continuation"] == mode
    assert len({protocol(m) for m in (*CANDIDATES, LOCAL_DIRECTION)}) == 3
    meta = dict(input_sha256="demo", vent_lonlat=[0., 0.])
    p = tmp_path / "trial.npz"
    write(p, dep, meta)
    check = read(p, meta)
    assert check.regional.continuation == post.continuation
    query = data.xy * 6.
    np.testing.assert_allclose(check.quantiles(query), dep.quantiles(query))
    np.testing.assert_allclose(check.draws(query), dep.draws(query))
    with np.load(p, allow_pickle=False) as packet:
        changed = dict(packet)
    changed["continuation"] = next(m for m in CANDIDATES if m != mode)
    np.savez(p, **changed)
    with pytest.raises(ValueError, match="protocol"):
        read(p, meta)
