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


def test_regularized_distance_is_directional_positive_and_frame_invariant():
    from src.empirical_isopach.joint_sps.minimum import _distance

    xy = np.array([[1., 0.], [2., 0.], [3., 0.]])
    rays = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    d = _distance(xy, rays)
    assert 0. < d[0] < min(d[1:]) and d[2] == d[3]
    angle = .27
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    np.testing.assert_allclose(_distance(8. * xy @ rot, rays @ rot) * 8., d)
    np.testing.assert_allclose(_distance(np.vstack((xy, xy[:1], [0., 0.])), rays), d)
    with pytest.raises(ValueError, match="nonvent"):
        _distance(np.zeros((3, 2)), rays)


def test_regularized_preserves_named_shapes_and_existing_excess():
    from src.empirical_isopach.joint_sps import evidence, minimum

    table = sparse_stack()
    with pytest.raises(ValueError, match="sparse-bed"):
        evidence.reconstruct(table, known_beds=False, minimum_seeds="regularized")
    _, _, _, ref, _ = evidence.reconstruct(table, resolution=(161, 240))
    _, survey, _, new, decision = evidence.reconstruct(table, resolution=(161, 240), minimum_seeds="regularized")
    assert decision["joint"]["minimum_seeds"] == "added"
    assert ref.volume_km3 < new.volume_km3 <= survey.volume_km3 * new.factor * (1 + 1.e-10)
    assert new.owners == ref.owners + (templates.EXCESS,)
    assert new.components[-1].observations.reported_minimum.any()
    np.testing.assert_array_equal(new.log_components(table.data.xy)[:, :-1], ref.log_components(table.data.xy))
    same, why = minimum.regularized(None, None, None, new, None)
    assert same is new and why == "existing excess"
    # The lower bounds from the deleted sites cannot leak into a training fold.
    _, _, _, reduced, d = evidence.reconstruct(table.select(table.data.row_ids < 16),
                                                resolution=(161, 240), minimum_seeds="regularized")
    assert d["joint"]["minimum_seeds"] == "insufficient positive support"
    assert templates.EXCESS not in reduced.owners


def test_regularized_does_not_double_count_or_discard_a_better_pool():
    from src.empirical_isopach.joint_sps import evidence, known, minimum

    table = sparse_stack()
    sections, _, _, model, _ = evidence.reconstruct(table, resolution=(161, 240))
    mesh = templates.Mesh(table.data, table.vent[1], (161, 240))
    beds = known.inventory(table, model.owners)
    pool = replace(model.components[0], name=known.POOL, owner=known.POOL)
    pooled = replace(model, components=model.components + (pool,), offsets=np.r_[model.offsets, -36.])
    result, status = minimum.regularized(table, sections, mesh, pooled, beds)
    assert status == "replaced pool"
    assert result.owners == model.owners + (templates.EXCESS,)
    assert result.components[0] is model.components[0]
    good = replace(result.components[-1], name=known.POOL, owner=known.POOL)
    incumbent = replace(result, components=model.components + (good,))
    unchanged, status = minimum.regularized(table, sections, mesh, incumbent, beds)
    assert status == "no training gain" and unchanged is incumbent


@pytest.mark.parametrize("mode", ["mixed", "adaptive"])
def test_mixed_refits_an_existing_excess_from_every_eligible_floor(mode):
    from src.empirical_isopach.joint_sps import evidence

    table = sparse_stack()
    table = replace(table, data=replace(table.data, reported_minimum=table.data.row_ids >= 18))

    def run(data, policy):
        return evidence.reconstruct(data, resolution=(161, 240), minimum_seeds=policy)[3]

    published = run(table, "off")
    mixed = run(table, mode)
    direct = run(table, "direct")
    assert published.owners == mixed.owners == direct.owners == ("A", templates.EXCESS)
    old = published.components[-1]
    new = mixed.components[-1]
    d = new.observations
    assert not old.observations.reported_minimum.any()
    np.testing.assert_array_equal(d.row_ids, direct.components[-1].observations.row_ids)
    np.testing.assert_allclose(d.log_value, direct.components[-1].observations.log_value)
    assert d.reported_minimum.sum() == 2
    if mode == "mixed":
        assert mixed.sharing["mixed_weight"] == pytest.approx(2 / (2 + 2 * 8))
    else:
        assert mixed.sharing["mixed_weight"] >= 2 / (2 + 2 * 8)
    # Check native spatial contrast, not just the offsets or metadata.
    contrast = new.field.log10_cm - old.field.log10_cm
    assert np.ptp(contrast) > 1.e-4
    held = run(table.select(table.data.row_ids != 19), mode)
    assert held.sharing["minimum_positions"] == 1
    assert held.components[-1].observations.reported_minimum.sum() == 1
    bounded = table.select(table.data.row_ids < 18)
    np.testing.assert_array_equal(run(bounded, "off").offsets, run(bounded, mode).offsets)


def test_mixed_fits_one_remainder_when_bounded_sites_cannot_identify_the_shape():
    from src.empirical_isopach.joint_sps import evidence

    _, one, _, model, _ = evidence.reconstruct(sparse_stack(), resolution=(161, 240), minimum_seeds="adaptive")
    assert model.owners == ("A", templates.EXCESS)
    assert model.sharing["directional_prior"]
    assert model.sharing["minimum_positions"] == 4
    assert model.components[-1].observations.reported_minimum.sum() == 4
    assert model.volume_km3 <= model.factor * one.volume_km3 * (1 + 1.e-10)


def test_adaptive_compares_only_all_seed_shapes_by_training_contour_quality(monkeypatch):
    from src.empirical_isopach.joint_sps import minimum

    def result(counts):
        model = SimpleNamespace(owners=("A", templates.EXCESS), counts=np.array(counts))
        sharing = dict(minimum_positions=4, directional_prior=False)
        return None, None, None, model, {"joint": {"shape_sharing": sharing}}

    monkeypatch.setattr(minimum, "turn_counts", lambda model: model.counts)
    clean = result([0, 0, 0])
    assert minimum.select_shape(clean, lambda: pytest.fail("Unnecessary second fit")) is clean
    rough = result([0, 1, 0])
    assert minimum.select_shape(rough, lambda: result([1, 0, 0])) is rough
    assert minimum.select_shape(rough, lambda: result([0, 0, 1])) is rough
    assert minimum.select_shape(rough, lambda: result([0, 1, 0])) is rough
    assert minimum.select_shape(rough, lambda: clean) is clean
    assert clean[-1]["joint"]["excess_review"]["shrunk"]
