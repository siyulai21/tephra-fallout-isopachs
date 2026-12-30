"""A post-fit angular constraint must survive compensation at the gap edges."""
from types import SimpleNamespace

import numpy as np
import pytest

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.core.distributions import Marginals
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models import reference_models, registry
from src.empirical_isopach.models.wrapped_angular import gap_thinning as thinning
from src.empirical_isopach.models.wrapped_angular.reach import _Pool

EARTH = EarthDomain.wgs84(61.)


def rays(degrees, radius=10.):
    angle = np.radians(degrees)
    return np.c_[np.sin(angle), np.cos(angle)] * np.array([EARTH.axis_scale, 1. / EARTH.axis_scale]) * radius


def test_only_broad_empty_arcs_count():
    # Arbitrary radial truncation, a half-circle and an intervening spoke.
    for angles in (range(0, 360, 10), [0, 60, 120, 180], [5, 30, 80, 115, 235], [10, 20, 30]):
        assert thinning.Gap.from_training(rays(angles), EARTH) is None
    gap = thinning.Gap.from_training(rays([30, 40, 70, 150]), EARTH)
    assert np.degrees(gap.width) == pytest.approx(240)
    assert np.degrees(gap.centre) % 360 == pytest.approx(270)


def test_envelope_including_seam_edges_and_poles():
    bearings = np.linspace(150., 390., 481)
    survey = np.array([30, 40, 70, 150])
    for rotation in (0., 83., 220.):
        data = rays(survey + rotation)
        gap = thinning.Gap.from_training(np.vstack([data[::-1], 2. * data, [0., 0.]]), EARTH)
        points = rays(bearings + rotation)
        for difference in [-5., -.3, 0., 1., 8.]:
            # Both signs, including a refit that pushes the tip outwards.
            change, _ = gap.adjustment(points, difference, 0.)
            assert np.all(change <= 0.)
            assert np.max(difference + change) <= 1.e-12
            assert change[240] < change[0]
            np.testing.assert_allclose(change, change[::-1], atol=1.e-12)
        for radius in (0., EARTH.rho_max):
            change, _ = gap.adjustment(rays(bearings, radius), .3, 0.)
            np.testing.assert_allclose(change, change[0], atol=1.e-12)


def test_disagreement_survives_an_already_fast_thinning_fit():
    gap = thinning.Gap(EARTH, np.radians(270.), np.radians(240.))
    # Even a negligible correction can mask a difference between fields.
    change, extra = gap.adjustment(rays([270., 150.], 30.), -4., 0.)
    pressure = np.log1p(30.**2 / (30.**2 + 3.**2))
    np.testing.assert_allclose(change, 0., atol=1.e-7)
    np.testing.assert_allclose(extra, [16. + pressure**2, 16.])


def test_pool_keeps_its_weights_and_uses_one_latent_shift():
    def law(mean):
        return Marginals(np.array([1.]), np.full((1, 3), mean), np.ones((1, 3)))
    pool = _Pool(law(0.), law(2.), np.array([0., .5, 1.]))
    shift = np.array([-.5, -1., -.25])
    latent = thinning._translate(pool, shift, 0.)
    np.testing.assert_allclose(latent.quantile(.5), pool.quantile(.5) + shift, atol=1.e-10)
    bed = thinning._translate(pool, shift, .3)
    np.testing.assert_array_equal(bed.weight, pool.weight)
    for part in (bed.original, bed.narrow):
        np.testing.assert_allclose(part.variances[0], 1.3)


def test_spurr_one_centimetre_tip_contracts():
    d, meta = audited_data(resolve_dataset("spurr-1992"))
    model = registry(*reference_models())[thinning.NAME]
    with using_numerics("accelerated"):
        field = model.fit(d, meta["vent_lonlat"][1])
        assert model.check(field)
        assert np.degrees(field.gap.width) == pytest.approx(235.07, abs=.01)
        earth = field.gap.earth
        theta = np.radians([270., 339.])
        xy = np.c_[np.sin(theta), np.cos(theta)] * [earth.axis_scale, 1. / earth.axis_scale]
        # Survey revisions move the unadjusted tips. Check that both 1 cm
        # crossings contract on the same rays, within the original neighbourhoods.
        radii = np.array([21.5, 40.])[:, None] + np.linspace(-1.5, 1.5, 61)
        sample = (xy[:, None, :] * radii[:, :, None]).reshape(-1, 2)
        before = field.current.median(sample).reshape(radii.shape)
        after = field.median(sample).reshape(radii.shape)
        contracted = (before > 0.) & (after < 0.)
        assert contracted.any(axis=1).all()
        xy *= radii[np.arange(len(theta)), contracted.argmax(axis=1)][:, None]
        np.testing.assert_allclose(field.distribution(xy).quantile(.5), field.median(xy), atol=1.e-9)
        bed = field.distribution(xy, True, .75)
        base = field.distribution(xy, True)
        np.testing.assert_allclose(bed.variances - base.variances, .75**2, atol=1.e-10)


def test_transition_and_edges_are_smooth():
    # At the centre, only the amplitude changes with total gap width.
    centre = rays([270.])
    changes = []
    for width in (180.01, 195., 210., 270.):
        half = np.radians(width / 2.)
        gap = thinning.Gap(EARTH, np.radians(270.), 2. * half)
        changes.append(gap.adjustment(centre, 1., 0.)[0][0])
        # Check the gap boundary and the end of its sampled-side shoulder.
        for edge in (270. + width / 2., 300. + width / 2.):
            angles = edge + np.array([-.001, 0., .001])
            offsets, _ = gap.adjustment(rays(angles), 1., 0.)
            assert np.all(offsets <= 0.)
            np.testing.assert_allclose(offsets, offsets[1], atol=1.e-8, rtol=0.)
    assert abs(changes[0]) < 1.e-6
    assert changes[1] == pytest.approx(changes[2] / 2.)
    assert changes[2] == pytest.approx(changes[3])


def test_radial_truncation_only_returns_original_fit(monkeypatch):
    data = SimpleNamespace(xy=rays(range(0, 360, 15)))
    original = object()

    def fit(survey, latitude, *, transport):
        assert survey is data and latitude == 61. and transport == "transport-trend"
        return original

    monkeypatch.setattr(thinning.reach, "fit", fit)
    assert thinning.fit(data, 61.) is original
