"""Map-level tests for the thickness–area continuation of independent fields."""
from dataclasses import replace

import numpy as np
import pytest

from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import PhaseTable, Reading
from src.empirical_isopach.models import phase_budget, phase_exponential, unresolved_ash
from src.empirical_isopach.thickness_area import continuation, contours
from src.empirical_isopach.visualization.deposit_field import PolarField
from src.empirical_isopach.visualization.deposit_integrals import within_cells


def observations(xy, cm):
    i = np.arange(len(xy))
    return Observations(xy, np.log(cm), i < 0, np.zeros(len(i)), i)


def fan():
    theta = np.tile(np.arange(8)*np.pi/4., 5)
    r = np.repeat([2., 6., 12., 20., 35.], 8)
    xy = r[:, None]*np.column_stack((np.sin(theta), np.cos(theta)))
    return observations(xy, np.exp(4.-r/5.))


def test_areas_against_reference_with_flat_cells_reversals_and_periodic_seam():
    z = np.random.default_rng(538).normal(size=(21, 12))
    z[2:7, :5] = 0.
    field = PolarField(np.linspace(0., 10., 21), z, .99)
    t = np.r_[.00001, .3, 1., 1.1, 2., 10000.]
    area = contours.superlevels(field, t)[0]
    np.testing.assert_allclose(continuation._areas(field, np.log(t)), area, atol=1e-11)


def test_exponential_recovers_known_slope_replaces_only_outer_columns():
    r = np.linspace(0., 160., 321)
    native = 4. - r/5. + .14*np.maximum(0., r-50.)
    z = np.repeat(native[:, None], 48, axis=1)/np.log(10.)
    field = PolarField(r, z, 1.)
    law, rows = continuation.estimate(field, fan(), protect=-3.)
    assert law.screen == "survey-majority"
    assert len(law.ranks) >= 5 and set(law.ranks) <= set(rows["rank"])
    assert law.rate == pytest.approx(.2/np.sqrt(np.pi))
    model = law.project(field)
    thick = z >= np.log10(law.anchor_cm)
    np.testing.assert_array_equal(model.log10_cm[thick], z[thick])
    assert model.log10_cm[-1, 0] < z[-1, 0]
    levels = law.anchor_cm*np.array([.99, .1, .00001])
    observed = np.sqrt(contours.superlevels(model, levels)[0])
    np.testing.assert_allclose(observed, law.start_km + np.log(law.anchor_cm/levels)/law.rate, rtol=2e-4)
    assert within_cells(model)[0] == pytest.approx(law.core_km3 + law.tail_km3, rel=1e-5)


def test_geometry_sensitivity_does_not_invent_a_screened_fit():
    d = fan().subset([1, 3, 10, 30])
    r = np.arange(101.)
    field = PolarField(r, (4.-r[:, None]/5.)*np.ones((1, 48))/np.log(10.), 1.)
    law, _ = continuation.estimate(field, d, protect=-1.)
    assert law.screen == "geometry-only" and not law.ranks
    assert law.rate == pytest.approx(.2/np.sqrt(np.pi))
    assert continuation.estimate(field, d, protect=-20.)[0] is None
    with pytest.raises(ValueError, match="finite"):
        continuation.estimate(field, d, protect=np.nan)
    with pytest.raises(ValueError, match="even"):
        continuation.estimate(replace(field, log10_cm=field.log10_cm[:, :-1]), d, protect=-1.)


def test_single_protects_positive_training_predictions_without_a_volume(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Unexpected volume calibration")

    monkeypatch.setattr(phase_budget, "_volume_rule", forbidden)
    d = fan()
    fit = phase_exponential.fit_single(d, 0., resolution=(129, 96))
    unit = fit.named["deposit"]
    assert unit.law is not None and unit.law.anchor_cm == pytest.approx(.01)
    np.testing.assert_allclose(fit.total_log_cm(d.xy), fit.model.logs(d.xy)[:, 0], atol=1e-12)
    balance = fit.model.balance(unit.native)
    assert balance["sequence_km3"] is balance["difference_km3"] is balance["residual_km3"] is None
    assert np.all(np.diff(unit.law.apply(np.linspace(-40., 5., 201))) >= 0.)


def test_condition_on_continued_named_map_before_fitting_ash():
    d = fan()
    xy = np.vstack([d.xy, d.xy * 30.])
    cm = np.r_[np.exp(d.log_value), np.exp(4.-np.linalg.norm(d.xy, axis=1)/12.)]
    n = len(d.xy)
    rows = tuple(Reading(str(i), str(i), "A" if i < n else "undifferentiated",
                         "single_phase" if i < n else "undifferentiated_distal",
                         "certain" if i < n else "unknown", (v,), "partial" if i < n else "complete")
                 for i, v in enumerate(cm))
    table = PhaseTable(observations(xy, cm), rows, (0., 0.), "synthetic")
    fit = phase_exponential.fit(table, ["A"], resolution=(129, 96))
    assert fit.excess is not None and fit.excess.law is not None
    unit = fit.named["A"]
    mapped = unit.apply(fit.model.logs(xy[n:])[:, 0])
    excess = fit.excess.support
    idx = excess.row_ids - n
    np.testing.assert_allclose(np.exp(excess.log_value) + np.exp(mapped[idx]), cm[n:][idx])
    assert np.any(mapped != fit.model.logs(xy[n:])[:, 0])
    expected = 10.**unit.grid().log10_cm + 10.**fit.excess.grid().log10_cm
    np.testing.assert_allclose(10.**fit.total_grid().log10_cm, expected, atol=1e-280)
    with pytest.raises(ValueError, match="volume reference"):
        unresolved_ash.fit(table, None, fit.model, unit.native)


def test_terminal_uses_local_slope_beyond_screen_without_changing_spatial_order():
    r = np.linspace(0., 250., 501)
    theta = np.arange(72) * np.pi / 36.
    x = r[:, None] * (1. + .15*np.cos(theta))
    field = PolarField(r, (4. - .2*x + .1*np.maximum(0., x-40.))/np.log(10.), 1.)
    local, _ = continuation.estimate(field, fan(), protect=-8.)
    assert local.ranks
    assert np.log(local.anchor_cm) == pytest.approx(-8.)
    sample = np.linspace(-15., 3., 201)
    assert np.all(np.diff(local.apply(sample)) > 0.)
    np.testing.assert_allclose(local.apply(sample[sample >= -8.]), sample[sample >= -8.])
    projected = local.project(field)
    np.testing.assert_array_equal(projected.log10_cm[x < 40.], field.log10_cm[x < 40.])
    # Angular order within an annulus is unchanged, including the seam.
    for old, new in zip(field.log10_cm, projected.log10_cm, strict=True):
        assert np.all(np.diff(new[np.argsort(old)]) >= 0.)
