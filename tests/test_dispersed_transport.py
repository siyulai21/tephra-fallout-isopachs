"""Independent checks of transport, the posterior envelope and distal scoring."""

import numpy as np
import pytest
from scipy.integrate import quad

from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular import regional
from src.empirical_isopach.models.wrapped_angular.field import Coefficients, RegionalField
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.geometry import (
    DISPERSED, DISPERSED_MODES, INCREMENT_FACTOR, LOCAL_DIRECTION, SCALES, SHAPES, TAPERED_ADVECTION,
    Continuation, basis, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.integrate import log_volume_mean_bound
from src.empirical_isopach.models.wrapped_angular.packet import read, write


@pytest.mark.parametrize("scale", SCALES)
def test_rate_integral_and_envelope(scale):
    rim = 2 * 6371.007180918
    r = np.r_[0., np.geomspace(.001, rim, 51)]
    points = np.column_stack([r * 0, r])
    q = np.hypot(r, scale)
    mode = Continuation(DISPERSED, upwind_variance=(0.,) * 16)
    means = transported_mean(points, 1., scale, mode)
    length = np.array(SHAPES)[:, 0]
    bound = np.log(100 * (scale / q)**2 / (1 + (q-scale)/length[:, None]))
    assert np.all(means <= np.tile(bound, (3, 1)) + 1.e-12)
    np.testing.assert_allclose(means[:, 0], np.log(100))
    # Former downwind runaway sector, shortest reach and greatest drift.
    k = SHAPES.index((30., .98, 0.))
    x = np.array([[0., 850.]])
    a = np.hypot(850., scale)
    d = 850 * np.sqrt(1 - (850/rim)**2)
    depth = (a - scale - .98*d*(1-scale/a)) / (30*(1-.98))
    survival = quad(lambda v: np.exp(-v)*np.exp(-v*depth), 0, np.inf, epsabs=1e-13)[0]
    predicted = transported_mean(x, 1., scale, mode)[k, 0]
    assert np.exp(predicted) == pytest.approx(100*(scale/a)**2*survival, rel=1e-9)


@pytest.mark.parametrize("family", ["wrapped", "three-harmonic"])
@pytest.mark.parametrize("gap", [0., 125.])
def test_increment_bound_includes_gap_and_local_terms(gap, family):
    r = np.r_[0., np.geomspace(.01, 12742., 100)]
    xy = np.column_stack((r*np.sin(r), r*np.cos(r)))
    raw, new = [basis(xy, 1., 12., 2., 1., family, Continuation(m, gap, (.5,)*16, .8))
                for m in (TAPERED_ADVECTION, DISPERSED)]
    np.testing.assert_allclose(new[0], raw[0], atol=1.e-14)
    delta = raw - raw[0]
    scale = np.sqrt(1 + np.sum(delta**2, axis=1)/(2*np.log(INCREMENT_FACTOR)))
    np.testing.assert_allclose(new - new[0], delta/scale[:, None], atol=1.e-14)
    assert np.all(np.exp(np.sum((new-new[0])**2, axis=1)/2) <= INCREMENT_FACTOR)
    assert np.linalg.eigvalsh(new @ new.T).min() > -1.e-10


def test_volume_bound_reaches_analytic_integral_for_fixed_isotropic_kernel():
    mode = Continuation(DISPERSED, upwind_variance=(1.,)*16)
    design = (48., 1., 1.)
    n = basis(np.zeros((1, 2)), 1., *design, continuation=mode).shape[1]
    beta = np.zeros((2, n))
    beta[:, 0] = [.25, -.25]
    cov = np.zeros((n, n))
    cov[0, 0] = .25
    shapes = [SHAPES.index((l, 0., 0.)) + j * len(SHAPES) for j, l in enumerate([30., 10000.])]
    group = Coefficients(design, np.arange(2), np.array(shapes), beta, cov)
    law = RegionalField(1., np.array([.7, .3]), [group], continuation=mode)
    expected = 0.
    for reach, amplitude, weight in [(30., 1., .7), (10000., -1., .3)]:
        def layer(r):
            q = np.hypot(r, 48.)
            return r * (48./q)**2 / (1 + (q-48.)/reach)
        expected += weight * np.exp(amplitude + 2) * 2*np.pi*.001 * quad(layer, 0., np.inf)[0]
    assert np.exp(log_volume_mean_bound(law)) == pytest.approx(expected, rel=1e-9)
    cov[-1, -1] = -1.e-13
    assert np.exp(log_volume_mean_bound(law)) >= expected * (1 - 1.e-10)
    cov[-1, -1] = -1.e-3
    with pytest.raises(ArithmeticError, match="Indefinite"):
        log_volume_mean_bound(law)
    with pytest.raises(ValueError, match="dispersed"):
        log_volume_mean_bound(RegionalField(1., law.weights, [group]))


@pytest.mark.parametrize("mode", DISPERSED_MODES)
def test_replay_and_held_value_independence(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(regional, "SCALES", (12.,))
    monkeypatch.setattr(regional, "GEOMETRIES", ((2., 1.),))
    monkeypatch.setattr(regional, "NOISES", (.55,))
    monkeypatch.setattr(regional, "ARCHIVES", ((0., 1., 1.),))
    theta = np.arange(16) * np.pi / 8
    train = Observations(4 * np.column_stack((np.sin(theta), np.cos(theta))),
                         2 + np.cos(theta), np.zeros(16, bool), np.zeros(16), np.arange(16))
    xy = np.array([[0., 0.], [120., 0.], [0., -1000.]])
    fields = []
    for log_y in (-3., 5.):
        test = Observations(xy, np.full(3, log_y), np.zeros(3, bool), np.zeros(3), np.arange(20, 23))
        dep, _, _, diag = fit(train, 47., target=test, continuation=mode)
        assert diag["directional_support"] > 0
        fields.append(dep)
    packet = tmp_path / "posterior.npz"
    meta = dict(vent_lonlat=[0., 47.], input_sha256="test")
    write(packet, fields[0], meta)
    for other in (fields[1], read(packet, meta)):
        np.testing.assert_allclose(fields[0].quantiles(xy), other.quantiles(xy))
        np.testing.assert_allclose(fields[0].draws(xy), other.draws(xy))
        assert log_volume_mean_bound(other.regional) == pytest.approx(log_volume_mean_bound(fields[0].regional))
    with np.load(packet, allow_pickle=False) as data:
        wrong = dict(data)
    wrong["continuation"] = LOCAL_DIRECTION
    np.savez(packet, **wrong)
    with pytest.raises(ValueError, match="protocol"):
        read(packet, meta)


def test_narrow_draws_resolve_exponentiated_angular_modes():
    from src.empirical_isopach.core.earth import EarthDomain
    from src.empirical_isopach.models.wrapped_angular.geometry import NARROW
    from src.empirical_isopach.models.wrapped_angular.integrate import joint_volumes

    class Harmonic:
        source = None

        def __init__(self, mode):
            self.regional = self
            self.continuation = Continuation(mode, 0., (1.,) * 16)

        def local(self, xy):
            return np.zeros(len(xy), bool)

        def coherent(self, count, seed):
            def draw(xy):
                theta = np.arctan2(xy[:, 1], xy[:, 0])
                return np.broadcast_to(2. * np.cos(24 * theta), (2, count, len(xy)))

            return draw

    data = Observations(np.array([[100., 0.]]), np.zeros(1), np.zeros(1, bool), np.zeros(1), np.arange(1))
    # The third harmonic of the exponentiated wave aliases onto 72 bearings.
    original = joint_volumes(Harmonic(DISPERSED), data, 0., counts=(2, 4))
    assert not original["passed"]
    refined = joint_volumes(Harmonic(NARROW), data, 0., counts=(2, 4))
    assert refined["passed"]
    assert [rule["bearings"] for rule in refined["quadrature"]] == [192, 288]
    area = np.pi * EarthDomain.wgs84(0.).rho_max**2
    np.testing.assert_allclose(refined["quantiles_km3"], 1.e-5 * area * np.i0(2.), rtol=1.e-7)


def test_seeded_draws_ignore_eigenvector_signs_and_rotations(monkeypatch):
    mode = Continuation(DISPERSED, upwind_variance=(1.,)*16)
    group = Coefficients((12., 1., 1.), np.array([0]), np.array([0]),
                         np.zeros((1, 3)), np.diag([1., 1., 4.]))
    law = RegionalField(1., np.ones(1), [group], continuation=mode)
    expected = law.coherent()
    original = np.linalg.eigh

    def alternate_eigenbasis(covariance):
        values, vectors = original(covariance)
        # The unit eigenspace has no preferred direction.
        vectors[:, :2] = vectors[:, :2] @ np.array([[.6, -.8], [.8, .6]])
        vectors[:, 2] *= -1
        return values, vectors

    monkeypatch.setattr(np.linalg, "eigh", alternate_eigenbasis)
    actual = law.coherent()
    for new, old in zip(actual.groups, expected.groups, strict=True):
        np.testing.assert_allclose(new[-1], old[-1], atol=1.e-14)
