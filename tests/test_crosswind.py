"""A missing flank is only informative while an axis has positive support."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.empirical_isopach.core.distributions import Marginals
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular import crosswind, reach

EARTH = EarthDomain.wgs84(48.)


def rays(angle, radius):
    a = np.deg2rad(angle)
    return np.c_[np.sin(a) * radius, np.cos(a) * radius] * [EARTH.axis_scale, 1 / EARTH.axis_scale]


def plume(axis=90.):
    xy = rays(axis + np.tile([-10, -5, 0, 5, 10], 4), np.repeat([9, 17, 39, 74], 5))
    return Observations(xy, -np.log(EARTH.rho(xy)), np.zeros(20), np.zeros(20), np.arange(20))


def test_axial_support_ends_at_coast_and_never_removes_measured_thickness():
    data = plume()
    model = crosswind.Flanks.from_training(data, 48.)
    assert model.bands
    np.testing.assert_array_equal(model.pressure(data.xy), 0.)
    p = model.pressure(rays(0., np.array([1, 7, 16, 74, 120, 350])))
    assert p[0] == 0. < p[1] < p[2] < p[3] < np.log(4.)
    assert p[3] == p[4] == p[5]
    assert model.pressure(rays(90., 350.))[0] == 0.
    assert model.pressure(rays(0., EARTH.rho_max))[0] == pytest.approx(0.)
    # A ceiling interrupts the gap at its bearing without establishing an axis.
    data.xy[0] = rays(0., 80.)[0]
    data.censored[0] = True
    guarded = crosswind.Flanks.from_training(data, 48.)
    assert guarded.pressure(data.xy).max() == 0.
    data.censored[:] = True
    assert not crosswind.Flanks.from_training(data, 48.).bands


def test_empty_sea_or_isotropic_support_and_duplicates():
    q = plume()
    q.xy = rays(np.arange(0, 360, 18), 20.)
    assert not crosswind.Flanks.from_training(q, 48.).bands
    d = plume().subset(np.tile(np.arange(5), 10))
    assert not crosswind.Flanks.from_training(d, 48.).bands
    assert not crosswind.Flanks.from_training(q, 48., membership=np.zeros(20)).bands
    with pytest.raises(ValueError, match="probability"):
        crosswind.Flanks.from_training(q, 48., membership=[1.1]*20)


def test_direction_turns_with_range_and_rotates_across_north():
    d = plume()
    d.xy[10:] = rays(np.tile([-10, -5, 0, 5, 10], 2), np.repeat([48, 90], 5))
    bands = crosswind.Flanks.from_training(d, 48.).bands
    assert bands[0].axis == pytest.approx(np.pi / 2)
    assert bands[-1].axis == pytest.approx(0.)
    first = crosswind.Flanks.from_training(plume(), 48.)
    other = plume(-2.)
    other.log_value += 12
    second = crosswind.Flanks.from_training(other, 48.)
    angles = np.arange(360)
    np.testing.assert_allclose(first.pressure(rays(angles, 111.)),
                               second.pressure(rays(angles-92, 111.)), atol=1e-12)


def constant(z):
    def distribution(xy, noise=False, log_sd=0.):
        return Marginals([1.], np.full((1, len(xy)), z), np.full((1, len(xy)), .25))
    return SimpleNamespace(distribution=distribution)


@pytest.mark.parametrize("n,active", [(0, False), (4, True)])
def test_review_reports_bands_separately_from_transport_centres(monkeypatch, capsys, tmp_path, n, active):
    from src.empirical_isopach import cli
    from src.empirical_isopach.models import review

    entry = dict(geological_screen=dict(disposition="inspect"),
                 grid_peak=dict(cm=50., radius_km=0., nearest_km=1.))
    report = {"baseline": "gap", "gap": entry, "angular-reach+crosswind": entry,
              "candidate_checks_passed": True,
              "crosswind_support": dict(bands=[{} for _ in range(n)], gradual_transport=active)}
    monkeypatch.setattr(review, "review", lambda *args, **kwargs: report)
    cli.main(["review", "mazama", "--model", "angular-reach+crosswind", "--output", str(tmp_path)])
    state = "active" if active else "inactive"
    assert f"{n} supported crosswind bands. Gradual transport {state}." in capsys.readouterr().out


def test_uncertainty_and_smooth_handoff():
    d = plume()
    xy = rays(np.array([0, 90, 120]), 250.)
    broad = constant(-3.)
    model = crosswind.correct(broad, d, 48.)
    p = model.flanks.pressure(xy)
    np.testing.assert_allclose(model.distribution(xy, True).variances[0], .25 + p*p)
    np.testing.assert_allclose(model.median(xy), -3. - p)
    support = reach.CrosswindSupport(np.array([np.pi/2]), np.empty((0, 2)))
    pool = reach.ProtectedReach(broad, constant(-1.), (), EARTH, support)
    model = crosswind.correct(pool, d, 48.)
    pred = model.median(xy)
    np.testing.assert_allclose(model.distribution(xy).quantile(.5), pred, atol=1e-8)
    assert pred[0] == pytest.approx(-3. - p[0])
    assert pred[1] > pred[2] > pred[0]
    # For two thick forecasts, the original narrow weight is retained.
    _, w, _ = crosswind.handoff(pool, xy, np.ones(3), np.zeros(3))
    np.testing.assert_array_equal(w, pool.narrow_weight(xy))
