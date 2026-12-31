"""Positive section floors are conditional on the training fit of the named fields."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import PhaseTable, Reading
from src.empirical_isopach.core.sections import reduce_sections
from src.empirical_isopach.joint_sps import templates, validation


def example():
    # Exact, partial, explicit minimum, no residual, named, alternative, ceiling and range.
    ids = np.arange(8)
    d = Observations(np.c_[ids, ids % 2], np.log([12., 10., 9., 3., 14., 8., 15., 6.]),
                     ids >= 6, np.zeros(8), ids, lower_censored=ids == 7,
                     interval_log_upper=np.where(ids == 7, np.log(9.), np.nan),
                     reported_minimum=ids == 2)
    labels = ("ALL", "ALL", "ALL", "ALL", "A", "A|B", "ALL", "ALL")
    rows = tuple(Reading(str(i), str(i), label,
                         "cumulative_all" if label == "ALL" else "single_phase",
                         "ambiguous" if i == 5 else "certain", (1.,),
                         "partial" if i in (1, 3, 4, 5) else "complete")
                 for i, label in enumerate(labels))
    return PhaseTable(d, rows, (0., 0.), "test")


def seeds(table, mode, scale=1.):
    named = [SimpleNamespace(owner=s, logs=lambda xy: np.zeros(len(xy))) for s in ("A", "B")]
    return templates.excess_evidence(table, reduce_sections(table), named,
                                     np.log([scale, 3 * scale]), minimum_seeds=mode)


def test_positive_floors_use_the_named_sum_and_preserve_qualifiers():
    table = example()
    ref, w, n = seeds(table, "off")
    assert list(ref.row_ids) == [0, 7]
    d, share, count = seeds(table, "direct")
    assert (share, count) == (w, n)
    assert list(d.row_ids) == [0, 1, 2, 7]
    np.testing.assert_allclose(np.exp(d.log_value), [8., 6., 5., 2.])
    assert list(d.reported_minimum) == [False, True, True, False]
    for i in (1, 2):
        kind, _, hi = validation._target(d, i)
        assert kind == "minimum" and hi == np.inf
    assert np.exp(d.interval_log_upper[-1]) == pytest.approx(5.)
    assert list(seeds(table, "direct", 3.)[0].row_ids) == []
    assert table.data.reported_minimum.sum() == 1
    with pytest.raises(ValueError, match="seed policy"):
        seeds(table, "bogus")


def test_bounded_support_counts_positions_and_is_recomputed_in_each_fold():
    table = example()
    rows = list(table.readings)
    for i in (4, 5):
        rows[i] = replace(rows[0], section=str(i), evidence=str(i))
    table = replace(table, readings=tuple(rows))
    assert list(seeds(table, "anchored")[0].row_ids) == [0, 1, 2, 4, 5, 7]
    train = table.select(table.data.row_ids != 5)
    assert list(seeds(train, "anchored")[0].row_ids) == [0, 4, 7]
    table.data.xy[5] = table.data.xy[4]
    assert not seeds(table, "anchored")[0].reported_minimum.any()


def test_fully_explained_stack_cannot_seed_a_residual():
    table = example()
    readings = list(table.readings)
    readings[1] = replace(readings[1], phases="A+B", scope="phase_subset")
    readings[4] = replace(readings[4], phases="A+C", scope="phase_subset")
    d, _, _ = seeds(replace(table, readings=tuple(readings)), "direct")
    assert list(d.row_ids) == [0, 2, 4, 7]
    assert list(d.reported_minimum) == [False, True, True, False]


def test_conditional_addition_preserves_existing_carriers():
    from src.empirical_isopach.joint_sps import known, minimum
    for owner in (templates.EXCESS, known.POOL):
        model = SimpleNamespace(owners=("A", owner))
        result, why = minimum.conditional(None, None, None, model, None)
        assert result is model and why == "existing carrier"


def test_conditional_addition_requires_perimeter_before_estimating_amount(monkeypatch):
    from src.empirical_isopach.joint_sps import minimum
    table = example()
    sections = reduce_sections(table)
    model = SimpleNamespace(owners=("A",), components=(), offsets=(), volume_km3=1.,
                            prior_km3=2., reference=None)
    mesh = SimpleNamespace(one=lambda *args: SimpleNamespace(
        segmented=lambda: SimpleNamespace(terminal={"screen": "sparse-brackets"})))
    monkeypatch.setattr(templates, "excess_evidence", lambda *a, **kw: (sections.data, 0., 4))
    monkeypatch.setattr(templates, "supported", lambda _: True)
    result, why = minimum.conditional(table, sections, mesh, model, None)
    assert result is model and why == "no perimeter support"


def sparse_stack():
    # Ten partial A beds near the vent. Six distal bounded totals and four
    # distal minima sample a more widely distributed unresolved component.
    xy = np.array([(1, 0), (-2, 0), (2, 1), (3, -1), (0, 3), (4, 2), (6, 1), (6, -1), (7, 0), (3, 0),
                   (2, 4), (20, -6), (40, 6), (10, 2), (29, -10), (4, -5), (31, 0), (19, 4), (28, 2), (10, -4)], float)
    ids = np.arange(len(xy))
    thickness = np.array([80, 16, 45, 22, 7, 11, 5, 6, 4, 30, 15, 4, .4, 9, 1, 10, 1.5, 3, 2, 5])
    data = Observations(xy, np.log(thickness), np.zeros(len(ids), bool), np.zeros(len(ids)), ids, reported_minimum=ids >= 16)
    rows = tuple(Reading(str(i), str(i), "A" if i < 10 else "ALL",
                         "single_phase" if i < 10 else "cumulative_all", "certain", (1.,),
                         "partial" if i < 10 else "complete") for i in ids)
    return PhaseTable(data, rows, (0., 0.), "synthetic")


def test_conditional_fit_changes_only_the_missing_component():
    from src.empirical_isopach.joint_sps import evidence, known

    table = sparse_stack()
    with pytest.raises(ValueError, match="sparse-bed"):
        evidence.reconstruct(table, known_beds=False, minimum_seeds="conditional")
    _, one, _, ref, _ = evidence.reconstruct(table, resolution=(161, 240))
    _, survey, _, new, decision = evidence.reconstruct(table, resolution=(161, 240), minimum_seeds="conditional")
    assert decision["joint"]["minimum_seeds"] == "added"
    assert survey.volume_km3 == one.volume_km3
    assert ref.volume_km3 < new.volume_km3 <= one.volume_km3 * (1 + 1.e-10)
    assert known.POOL not in new.owners
    assert new.owners == ref.owners + (templates.EXCESS,)
    assert new.components[-1].observations.reported_minimum.any()
    assert new.components[-1].terminal["thinner_sites"] > 0
    np.testing.assert_allclose(new.log_components(table.data.xy)[:, :-1], ref.log_components(table.data.xy),
                               rtol=0., atol=0.)
