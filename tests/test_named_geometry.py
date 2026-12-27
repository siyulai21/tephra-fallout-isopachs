"""Direct tests for the conditional named reach experiment."""
from dataclasses import replace

import numpy as np
import pytest

from src.empirical_isopach.core.catalog import data_directory, datasets
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import PhaseTable, Reading, read_phases
from src.empirical_isopach.core.sections import reduce_sections
from src.empirical_isopach.joint_sps import fit, named_geometry as ng, templates
from src.empirical_isopach.joint_sps.section_geometry import _cost
from src.empirical_isopach.joint_sps.templates import EXCESS


def example():
    # Same stack logged with and without identification, plus an open section.
    labels = ["A", "unknown", "ALL", "ALL", "A", "unknown", "A"]
    keys = ["mixed", "mixed", "total", "partial", "range", "range", "allocated"]
    rows = tuple(Reading(str(i), key, label, "cumulative_all" if label == "ALL" else "single_phase",
                         "unknown" if label == "unknown" else "certain", (),
                         "partial" if key == "partial" else "complete")
                 for i, (key, label) in enumerate(zip(keys, labels, strict=True)))
    index = np.arange(7)
    bounds = np.isin(index, [4, 5])
    data = Observations(np.zeros((7, 2)), np.log([8., 2., 10., 1., 7., 2., 8.]),
                        bounds, np.zeros(7), index, lower_censored=bounds,
                        interval_log_upper=np.log([np.nan] * 4 + [9., 4., np.nan]))
    return PhaseTable(data, rows, (0., 0.), "example")


def test_remaining_mass_respects_disjoint_beds_limits_and_unknown_labels():
    t = example()
    ids = reduce_sections(t).ids
    z = np.tile(np.log([5., 2., 1.]), (len(ids), 1))
    shares, scores = ng._remaining(t, ids, z, ("A", "B", EXCESS))
    # 3 cm exceeds the 2 cm remainder even though 8 cm is below the 10 cm total.
    assert scores[0] > 0. and scores[1] < 0.
    np.testing.assert_allclose(shares[0], [0., 2/3, 1/3])
    np.testing.assert_allclose(shares[1], [5/8, 2/8, 1/8])
    assert scores[2] == scores[3] == 0. and scores[4] > 0.
    assert shares[4, 0] == 0. and not shares[2].any()
    # The 2–4 cm unmatched interval remains 2–4. A 5 cm prediction is too high.
    z[3, 1] = np.log(4.)
    assert ng._remaining(t, ids, z, ("A", "B", EXCESS))[1][3] > 0.
    # A subtotal alone cannot be forced up to the full local total.
    assert ng._remaining(t, ids, z[:, :2], ("A", "B"))[1][1] == 0.
    # One observed package accounts for both hypothesis lobes together.
    shares, _ = ng._remaining(t, ids, z, ("A", "A", EXCESS))
    np.testing.assert_array_equal(shares[0], [0., 0., 1.])


def test_signed_limits_do_not_turn_into_detections():
    t = example()
    ids = reduce_sections(t).ids
    z = np.tile(np.log([5., 1.]), (len(ids), 1))
    t.data.censored[2] = True
    assert ng._remaining(t, ids, z, ("A", EXCESS))[1][1] == 0.
    z[1, 0] = np.log(12.)
    assert ng._remaining(t, ids, z, ("A", EXCESS))[1][1] > 0.
    t.data.censored[2] = False
    t.data.reported_minimum[2] = True
    assert ng._remaining(t, ids, z, ("A", EXCESS))[1][1] == 0.
    z[1, 0] = np.log(2.)
    assert ng._remaining(t, ids, z, ("A", EXCESS))[1][1] < 0.


def test_contrasts_ignore_local_scale_and_site_agreement_requires_replication():
    err = np.array([-1., .2, 1.7])
    np.testing.assert_allclose(ng._contrast(err), ng._contrast(err + 4.))
    assert abs(ng._contrast(err).sum()) < 1.e-12
    steps = np.ones((2, 3, 5))
    steps[1, 0] = 0.
    steps[1, 1] = -1.
    beta, scale = ng._agreement(steps)
    np.testing.assert_allclose(scale, [0., 0., .5])
    assert not beta[:2].any() and (beta[2] == 1.).all()


def test_conditional_step_keeps_the_default_and_additivity():
    d = next(row for row in datasets() if row["slug"] == "b-tm")
    table = read_phases(data_directory()/d["phases_file"])
    prepared = templates.prepare(table, resolution=(161, 240))
    sections = prepared[0]
    _, original = fit.assemble(table, *prepared)
    _, candidate = fit.assemble(table, *prepared, named_reach=True)
    assert original.named_reach is None and candidate.named_reach["status"] == "updated"
    assert _cost(table, sections, candidate) < _cost(table, sections, original)
    np.testing.assert_array_equal(original.components[-1].field.log10_cm,
                                  candidate.components[-1].field.log10_cm)
    assert any(not np.array_equal(c.field.log10_cm, p.field.log10_cm)
               for c, p in zip(candidate.components[:-1], original.components[:-1], strict=True))
    np.testing.assert_allclose(np.exp(candidate.log_total(table.data.xy)),
                               np.exp(candidate.log_components(table.data.xy)).sum(axis=1))
    assert candidate.volume_km3 == pytest.approx(candidate.named_km3 + candidate.volumes[EXCESS])
    with pytest.raises(ValueError):
        ng.refine(table, sections, candidate)
    with pytest.raises(ValueError):
        fit.assemble(table, *prepared, segmented=False, named_reach=True)
    assert all(c.terminal["segmented"] for c in candidate.components)
    r = candidate.components[0].field.radii
    w = ng._window(candidate.components[0], r)
    assert w[0] == 0. and w.max() <= 1.


def test_a_new_bend_retains_the_original_components_and_amounts(monkeypatch):
    d = next(row for row in datasets() if row["slug"] == "b-tm")
    table = read_phases(data_directory()/d["phases_file"])
    prepared = templates.prepare(table, resolution=(161, 240))
    _, original = fit.assemble(table, *prepared)
    monkeypatch.setattr(ng, "_guard", lambda *args: ("Subtotal", 1.))
    held = ng.refine(table, prepared[0], original)
    assert held.named_reach["status"] == "shape retained"
    assert held.named_reach["flag"] == ("Subtotal", 1.)
    assert held.components is original.components and held.offsets is original.offsets


def test_closed_circle_and_fluted_contour_have_different_bend_counts():
    from src.empirical_isopach.visualization.deposit_field import PolarField

    r = np.linspace(0., 3., 101)
    rings = PolarField(r, np.repeat(1. - r[:, None], 240, axis=1), 1.)
    fluted = replace(rings, log10_cm=1. - r[:, None] / (1. + .25*np.cos(8.*rings.angles)))
    assert not next(ng._flags(rings, [1.])).any()
    assert next(ng._flags(fluted, [1.])).any()
