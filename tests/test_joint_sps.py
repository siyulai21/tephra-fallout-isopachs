"""Conservation, observation operators and blocked prediction for joint SPS."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import check_grad

from src.empirical_isopach.core.catalog import data_directory, datasets
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import PhaseTable, Reading, read_phases
from src.empirical_isopach.core.sections import reduce_sections
from src.empirical_isopach.joint_sps import continuation as tail, fit, review, templates, validation
from src.empirical_isopach.joint_sps.surveys import folds, scenarios


def case(slug):
    row = next(d for d in datasets() if d["slug"] == slug)
    return read_phases(data_directory()/row["phases_file"])


def test_previous_joint_fit_keeps_directional_support_on_the_reference(monkeypatch):
    calls = []

    def record(self, label, data, subtotals=None, *, ring_support=False):
        calls.append((label, ring_support))

    monkeypatch.setattr(templates.Mesh, "one", record)
    templates.prepare(case("mount-st-helens-1980"), named_directional=False)
    assert calls[0] == ("Survey", True)
    assert len(calls) > 1
    assert all(label != "Survey" and not enabled for label, enabled in calls[1:])


def test_named_directional_uses_only_the_package_training_rows(monkeypatch):
    table = case("mount-st-helens-1980")
    calls = {}

    def record(self, label, data, subtotals=None, *, ring_support=False):
        calls[label] = (ring_support, data.xy)

    monkeypatch.setattr(templates.Mesh, "one", record)
    has_package = []
    for _, mask in folds(table):
        train = table.select(~mask)
        calls.clear()
        templates.prepare(train)
        assert calls.pop("Survey")[0]
        packages = templates.packages(train)
        assert calls.keys() == packages.keys()
        has_package.append(bool(calls))
        for label, (enabled, xy) in calls.items():
            assert enabled
            np.testing.assert_array_equal(xy, packages[label].xy)
            assert not set(map(tuple, xy)).intersection(map(tuple, table.data.xy[mask]))
    assert any(has_package)


def test_split_bed_uses_one_directional_fit_and_falls_back_with_the_same_policy(monkeypatch):
    table = case("mazama")
    calls = []

    def split(data, latitude, bearing, xy, *, ring_support=False):
        calls.append(("split", ring_support))
        raise ValueError("Need positive support on both sides of the proposed split")

    def record(self, label, data, subtotals=None, *, ring_support=False):
        if label == "LPU":
            calls.append((label, ring_support))

    monkeypatch.setattr(templates, "split_unit", split)
    monkeypatch.setattr(templates.Mesh, "one", record)
    options = scenarios("mazama")["split"]
    templates.prepare(table, **options)
    templates.prepare(table, named_directional=False, **options)
    assert calls == [("split", True), ("LPU", True), ("split", False), ("LPU", False)]


def test_named_directional_keeps_the_reference_and_residual_fit_separate(monkeypatch):
    calls = []
    original = templates.Mesh.one

    def observe(self, label, data, subtotals=None, *, ring_support=False):
        calls.append((label, ring_support))
        return original(self, label, data, subtotals, ring_support=ring_support)

    from src.empirical_isopach.joint_sps.evidence import reconstruct
    monkeypatch.setattr(templates.Mesh, "one", observe)
    _, single, base, model, _ = reconstruct(case("mount-st-helens-1980"),
                                            resolution=(161, 240))
    assert base.reference.field is single.components[0].field
    assert model.prior_km3 == single.volume_km3
    assert calls[0] == ("Survey", True)
    assert calls[-1] == (templates.EXCESS, False)
    assert len(calls) > 2 and all(flag for _, flag in calls[1:-1])


def test_segmented_primitive_matches_maps_at_joins_and_inside_last_segment():
    k = .03
    x = 11.
    t = 1.7
    estimate = dict(outer_cm=t, outer_sqrt_area_km=x, rate_per_km=k, mapped_core_km3=.01)
    q = np.arange(8)
    joins = x + np.log(4.) * np.cumsum(np.sqrt(2.)**q) / k
    np.testing.assert_allclose(tail.segmented_drop(k*(joins-x)), (q+1)*np.log(4.))
    for stop in (x, x + 5., joins[2], joins[-1] + 10.):
        area = quad(lambda u: 2.e-5*u*t*np.exp(-tail.segmented_drop(k*(u-x))),
                    x, stop, points=joins[joins < stop])[0]
        result = tail.segmented_tail(estimate, stop)
        assert result["volume_km3"] == pytest.approx(.01 + area, rel=1.e-10)


def test_prior_is_flat_in_range_and_differentiates_total_mass():
    def evaluate(a):
        return fit.penalty(np.log([2., 1.]), a, 3., fit.VOLUME_FACTOR)
    for scale in (.5, 1., 2.):
        loss, grad = evaluate(np.full(2, np.log(scale)))
        assert loss == pytest.approx(0., abs=1e-20)
        np.testing.assert_allclose(grad, 0., atol=1e-12)
    for scale in (.49, 2.01):
        assert evaluate(np.full(2, np.log(scale)))[0] > 0.
    for x in (-2., 2.):
        start = np.repeat(x, 2)
        assert check_grad(lambda v: evaluate(v)[0], lambda v: evaluate(v)[1], start) < 1.e-5
        g = evaluate(start)[1]
        assert g[0] == pytest.approx(2*g[1])
        assert np.sign(g[0]) == np.sign(x)


def test_unknown_labels_do_not_become_either_lobe_or_a_zero():
    owners = ("L", "L", "A+B", templates.EXCESS)
    assert templates.resolve("A", owners) == ()
    assert templates.resolve("L+B+A", owners) == (0, 1, 2)
    assert templates.resolve("L+X", owners) == ()
    r = Reading("1", "s", "L|A+B", "single_phase", "ambiguous", (2.,), "complete")
    assert fit.alternatives(r, owners) == ((0, 1), (2,))
    assert not fit.alternatives(replace(r, attribution="unknown"), owners)
    assert not fit.alternatives(replace(r, phases="L|X"), owners)


def test_only_open_complete_positive_discrepancies_seed_excess():
    class One:
        owner = "A"

        def logs(self, xy):
            return np.zeros(len(xy))

    readings = tuple(Reading(str(i), str(i), "A" if i == 0 else "ALL",
                             "single_phase" if i == 0 else "cumulative_all",
                             "certain", (2.,), "partial" if i == 1 else "complete")
                     for i in range(6))
    ids = np.arange(6)
    data = Observations(np.c_[ids, ids], np.log([2., 2., 2., 2., .5, 3.]), ids == 2,
                        np.zeros(6), ids, reported_minimum=ids == 3)
    table = PhaseTable(data, readings, (0., 0.), "example")
    positive = templates.excess_support(table, reduce_sections(table), [One()], np.zeros(1))
    np.testing.assert_array_equal(positive.row_ids, [5])
    np.testing.assert_allclose(np.exp(positive.log_value), [2.])


def test_real_partitions_no_double_count_or_spatial_leakage():
    for slug in ("ilopango-tbj", "shikotsu-1"):
        table = case(slug)
        alternatives = [set(templates.packages(table, **cfg)) for cfg in scenarios(slug).values()]
        if slug == "shikotsu-1":
            # A11–13 now constrain the broader package. Only seven basal rows
            # remain, below the eight positions required for their own map.
            assert alternatives == [{"Spfa1_package"}, set()]
            assert sum(r.phases == "basal_fall" for r in table.readings) == 7
            # Replay the previous attribution to exercise both alternatives.
            earlier = table.select(np.array([r.section != "A9" for r in table.readings]))
            earlier = replace(earlier, readings=tuple(
                replace(r, phases="basal_fall", section_completeness="partial")
                if r.section in {"A11", "A12", "A13"} else r for r in earlier.readings))
            alternatives = [set(templates.packages(earlier, **cfg)) for cfg in scenarios(slug).values()]
            assert alternatives == [{"Spfa1_package"}, {"basal_fall"}]
        assert all(alternatives) and not alternatives[0] & alternatives[1]
        for _, ix in folds(table):
            train, test = table.select(~ix), table.select(ix)
            assert not set(map(tuple, train.data.xy)) & set(map(tuple, test.data.xy))
            assert not {r.section for r in train.readings} & {r.section for r in test.readings}


def test_joint_sps_conserves_volume_and_point_thickness_under_both_laws():
    table = case("b-tm")
    prepared = templates.prepare(table, resolution=(161, 240))
    for segmented in (False, True):
        free, j = fit.assemble(table, *prepared, segmented=segmented)
        assert set(j.owners) == {"P1", "P2", templates.EXCESS}
        assert j.prior_km3 == j.reference.volume() and j.factor == 2.
        assert free.prior_km3 is None
        trace = list(validation.evidence(table, prepared[0], j))
        assert len(trace) == len(table.readings)
        assert any(r["operator"] == "mixture" for r in trace)
        assert j.volume_km3 == pytest.approx(j.named_km3 + j.volumes[templates.EXCESS])
        xy = table.data.xy
        terms = np.exp(j.log_components(xy))
        np.testing.assert_allclose(terms.sum(1), np.exp(j.log_total(xy)))
        np.testing.assert_allclose(terms[:, :2].sum(1), np.exp(j.log_total(xy, named_only=True)))
        np.testing.assert_allclose(sum(10.**g.log10_cm for g in j.grids().values()),
                                   10.**j.total_grid().log10_cm, atol=1.e-12, rtol=1.e-11)
        for c, a in zip(j.components, j.offsets, strict=True):
            assert review.quadrature(c, a) == pytest.approx(c.volume(a), rel=1.e-3)
            top = c.levels[-1]
            z = np.linspace(top-5., top+4., 100)
            assert np.all(np.diff(c.project(z)) >= 0.)
            np.testing.assert_array_equal(z[z >= top], c.project(z[z >= top]))
        missing = list(validation.records(table, free.reference))
        assert missing and all("joint" not in row for row in missing)
        terms = list(fit._evidence(table, prepared[0], j.components))
        for term in terms:
            assert check_grad(lambda v: term(v)[0], lambda v: term(v)[1], j.offsets) < .001


def test_incomplete_phase_membership_only_implies_one_sided_information():
    r = Reading("id", "sect", "A+B", "phase_subset", "certain", (2.,), "partial")
    d = Observations([[0., 0.]], [np.log(2.)], [False], [0.], [1])
    owners = ("A", "C", templates.EXCESS)
    assert fit.operator(r, owners, d, 0) == ("cap", ((0,),))
    minimum = replace(d, reported_minimum=[True])
    assert fit.operator(r, owners, minimum, 0) == ("section", ())
    assert fit.operator(r, ("A+B+C",), minimum, 0) == ("floor", ((0,),))
    upper = replace(d, censored=[True])
    assert fit.operator(r, ("A+B+C",), upper, 0) == ("section", ())
    assert fit.operator(replace(r, attribution="unknown"), owners, d, 0) == ("section", ())
    alternative = replace(r, phases="A+B|A+C", attribution="ambiguous")
    assert fit.operator(alternative, owners, d, 0) == ("cap", ((0,),))
    assert fit.operator(alternative, ("B", "C"), d, 0) == ("section", ())


def test_package_hinges_preserve_intervals_and_do_not_pull_a_feasible_sum():
    class Column:
        owner = name = "A"

        def logs(self, xy):
            return np.zeros(len(xy))

    r = Reading("id", "sect", "A+B", "phase_subset", "certain", (2., 4.), "partial")
    d = Observations([[0., 0.]], [np.log(2.)], [True], [0.], [1],
                     lower_censored=[True], interval_log_upper=[np.log(4.)])
    t = PhaseTable(d, (r,), (0., 0.), "data")
    sections = reduce_sections(t)
    (cap,) = fit._evidence(t, sections, [Column()])
    assert cap(np.log([3.]))[0] == 0.
    assert cap(np.log([5.]))[1][0] > 0.
    Column.owner = "A+B+C"
    (floor,) = fit._evidence(t, sections, [Column()])
    assert floor(np.log([3.]))[0] == 0.
    assert floor(np.log([1.]))[1][0] < 0.
    assert d.interval[0] and d.log_value[0] == np.log(2.)


def _check_component_joins(joint):
    from src.empirical_isopach.thickness_area.contours import rank_table
    from src.empirical_isopach.thickness_area.terminal import segmented_estimate

    extended = set()
    for c in (joint.reference, *joint.components):
        ranks, _, _ = rank_table(c.field, c.observations)
        # Recompute the primary band using only provable thin-side sites.
        ref = segmented_estimate(ranks.assign(thinner_sites=ranks.bounded_thinner_sites),
                                 np.sqrt(np.pi) * c.field.radii[-1])
        if ref is None:
            assert c.terminal["screen"] == "model-slope"
            continue
        if ref["screen"] == "extended-perimeter":
            extended.add(c.name)
        assert c.terminal == ref
    return extended


def test_component_and_section_joins_match_single_field_before_joint_calibration():
    table = case("mazama")
    args = templates.prepare(table, resolution=(161, 240), **scenarios("mazama")["split"])
    free, joint = fit.assemble(table, *args, published_km3=10.)
    assert joint.prior_km3 == 10. and joint.prior_km3 != joint.reference.volume()
    assert 2. * joint.prior_km3 < joint.volume_km3 < free.volume_km3
    assert templates.EXCESS in joint.owners
    assert any(c.owner != templates.EXCESS for c in joint.components)
    _check_component_joins(joint)


def test_extended_perimeter_applies_to_named_and_unassigned_ash():
    # Two full rings establish the inner band. A narrow distal fan supplies
    # thin-side brackets with limited hull coverage. Rotate the total stations
    # so they are distinct from the named beds and give them a positive excess.
    ring = np.arange(0., 360., 45.)
    bearings = np.r_[ring, ring, np.linspace(-30., 30., 5)]
    radii = np.repeat([20., 80., 200.], [len(ring), len(ring), 5])
    angles = np.deg2rad(np.r_[bearings, bearings + 10.])
    xy = np.tile(radii, 2)[:, None] * np.c_[np.cos(angles), np.sin(angles)]
    bed = 100. * np.exp(-radii / 40.)
    thickness = np.r_[bed, 3. * bed]
    rows = tuple(Reading(str(i), str(i), "A" if i < len(bed) else "ALL",
                         "single_phase" if i < len(bed) else "cumulative_all",
                         "certain", (v,), "complete") for i, v in enumerate(thickness))
    n = len(rows)
    data = Observations(xy, np.log(thickness), np.zeros(n, bool), np.zeros(n), np.arange(n))
    table = PhaseTable(data, rows, (0., 0.), "synthetic")
    args = templates.prepare(table, resolution=(161, 240))
    _, joint = fit.assemble(table, *args, published_km3=10.)
    assert {"A", templates.EXCESS} <= _check_component_joins(joint)


def test_section_warp_orders_every_ray_and_respects_the_angular_seam():
    from src.empirical_isopach.joint_sps import section_geometry as geo

    angles = np.linspace(0., 2*np.pi, 121)
    shift = geo._shift(geo._basis(angles) @ [1., 5., -4., 3., 1.])
    assert np.max(abs(shift)) <= np.log(2.)
    r = np.linspace(0., 10., 51)[:, None]
    shifted = geo._radius(r, 10., shift)
    assert (np.diff(shifted, axis=0) > 0.).all()
    np.testing.assert_allclose(shifted[:, 0], shifted[:, -1])
    np.testing.assert_allclose(shifted[[0, -1]], np.tile([[0.], [10.]], len(angles)))


def test_geometry_uses_intact_limits_and_ranges_without_inventing_zeroes():
    from types import SimpleNamespace
    from src.empirical_isopach.joint_sps import section_geometry as geo

    ix = np.arange(6)
    data = Observations(np.c_[[0, 0, 1, 2, 3, 4], ix*0], np.log([5., 5., 2., 6., 4., 3.]),
                        np.isin(ix, [1, 2, 3]), ix*0, ix,
                        lower_censored=np.isin(ix, [2, 3]),
                        interval_log_upper=np.where(np.isin(ix, [2, 3]), np.log(8.), np.nan),
                        reported_minimum=ix == 4)
    rows = tuple(Reading(str(i), str(i), "A" if i == 3 else "ALL",
                         "single_phase" if i == 3 else "cumulative_all", "certain", (1.,),
                         "partial" if i == 5 else "complete") for i in ix)
    t = PhaseTable(data, rows, (0., 0.), "test")
    sec = reduce_sections(t)
    model = SimpleNamespace(owners=("A", templates.EXCESS))
    obs, w, assigned = geo._intact(t, sec, model)
    np.testing.assert_array_equal(obs.row_ids, ix[:5])
    np.testing.assert_allclose(w, [.5, .5, 1., .5, 1.])
    np.testing.assert_array_equal(assigned, ix[:5] == 3)
    assert obs.censored[1] and not obs.interval[1]
    assert obs.interval[2] and obs.interval_log_upper[2] == np.log(8.)
    assert obs.censored[3] and not obs.interval[3] and obs.log_value[3] == np.log(8.)
    assert obs.reported_minimum[4] and sec.data.interval[3]
    np.testing.assert_allclose(np.exp(obs.log_value), [5., 5., 2., 8., 4.])


@pytest.mark.parametrize("omit, status", [
    pytest.param({"BBS2021", "SP2006-FLAT", "M2015-NOB-I"}, "retained", id="without-both"),
    pytest.param({"M2015-NOB-I"}, "updated", id="montana"),
    pytest.param({"BBS2021", "SP2006-FLAT"}, "retained", id="little-lake"),
    pytest.param(set(), "retained", id="all-sections"),
])
def test_intact_pressure_changes_reach_but_not_named_shapes_or_the_seed_set(omit, status):
    from src.empirical_isopach.joint_sps import section_geometry as geo

    t = case("mazama")
    if omit:
        assert omit <= {r.section for r in t.readings}
        t = t.select(np.array([r.section not in omit for r in t.readings]))
    args = templates.prepare(t, resolution=(161, 240), **scenarios("mazama")["split"])
    sections, mesh, _, named, _ = args
    fixed = tuple(c.segmented() for c in named)
    initial = fit.calibrate(t, sections, fixed)
    seeds = templates.excess_support(t, sections, fixed, initial)
    original = mesh.one(templates.EXCESS, seeds).segmented()
    # Montana makes the gain positive after sharing. Little Lake reverses it.
    _, result = fit.assemble(t, *args)
    assert 0. < result.sharing["applied"] <= 1.
    assert result.prior_km3 == pytest.approx(args[2].segmented().volume())
    assert result.reach["status"] == status
    if status == "updated":
        assert result.reach["gain"] > 0.
    else:
        assert result.reach["gain"] < 0.
    # Isolate the intact-section step on the original unshared seed too.
    parts = fixed + (original,)
    offsets = fit.calibrate(t, sections, parts, result.prior_km3)
    control = geo.refine(t, sections, replace(result, components=parts, offsets=offsets,
                                              sharing=None, reach=None))
    assert control.reach["status"] == "updated" and control.reach["gain"] > 0.
    assert not np.allclose(control.components[-1].field.log10_cm, original.field.log10_cm)
    assert result.reach["sections"] == sections.completeness.count("complete") > len(seeds.xy)
    assert not np.allclose(result.components[-1].field.log10_cm, original.field.log10_cm)
    np.testing.assert_array_equal(result.components[-1].observations.row_ids, seeds.row_ids)
    for a, b in zip(result.components[:-1], fixed, strict=True):
        assert a.field is b.field
    # Centring removes pressure to move if the training logs are all seeds.
    start = replace(result, components=fixed + (original,), reach=None)
    delta = geo._proposal(sections.data.subset(np.isin(sections.data.row_ids, seeds.row_ids)),
                          np.ones(len(seeds.xy)), np.zeros(len(seeds.xy), bool), start)
    np.testing.assert_array_equal(delta, 0.)
    with pytest.raises(ValueError, match="initial"):
        geo.refine(t, sections, result)


def test_named_sum_excludes_excess_when_the_complete_stack_is_allocated():
    from types import SimpleNamespace

    records = (Reading("ab", "s", "A+B", "phase_subset", "certain", (5.,), "complete"),
               Reading("u", "t", "ALL", "cumulative_all", "unknown", (5.,), "complete"))
    d = Observations(np.array([[1., 2.], [1., 3.]]), np.log([5., 5.]),
                     np.zeros(2, bool), np.zeros(2), np.arange(2))
    table = PhaseTable(d, records, (0., 0.), "example")
    parts = [SimpleNamespace(owner=name) for name in ("A", "B", templates.EXCESS)]
    direct, total = fit._blocks(table, reduce_sections(table), parts)
    assert direct[1] == [((0, 1),)]
    assert dict(zip(total[4], total[1], strict=True)) == {"s": ((0, 1),), "t": ((0, 1, 2),)}
    assert direct[2].sum() + total[2].sum() == 2.


def test_minima_only_extrapolation_cannot_claim_a_thin_side():
    t = case("cerro-negro-1995")
    sections, _, reference, *_ = templates.prepare(t, resolution=(161, 240))
    assert sections.data.reported_minimum.all()
    assert reference.terminal["screen"] == "one-sided scenario"
    assert reference.terminal["thinner_sites"] == reference.terminal["bracketed_ranks"] == 0


def test_sharing_uses_bounded_open_sections_including_nonpositive_differences():
    class Named:
        owner = "A"

        def logs(self, xy):
            return np.log(np.full(len(xy), 2.))

    # At 2 cm of modeled A, the 8–12 interval leaves 75% at its lower end.
    # The exact 2 and 1 leave zero. The ceiling, partial and allocated A
    # cannot set a fraction, even where a large deposit was measured.
    readings = tuple(Reading(str(i), str(i), "A" if i == 5 else "ALL",
                             "single_phase" if i == 5 else "cumulative_all",
                             "certain", (1.,), "partial" if i == 4 else "complete")
                     for i in range(6))
    i = np.arange(6)
    upper = np.full(6, np.nan)
    upper[0] = np.log(12.)
    d = Observations(np.c_[i, i], np.log([8., 2., 1., 9., 10., 12.]), (i == 0) | (i == 3),
                     np.zeros(6), i, lower_censored=i == 0, interval_log_upper=upper)
    table = PhaseTable(d, readings, (0., 0.), "example")
    seeds, weight, n = templates.excess_evidence(table, reduce_sections(table), [Named()], np.zeros(1))
    assert n == 3 and weight == pytest.approx(.25)
    np.testing.assert_array_equal(seeds.row_ids, [0])
    np.testing.assert_allclose(np.exp(seeds.log_value), [6.])


def test_shape_sharing_centres_once_and_requires_a_new_supported_anchor(monkeypatch):
    from src.empirical_isopach.visualization.deposit_field import PolarField
    from types import SimpleNamespace

    obs = SimpleNamespace(xy=np.array([[0., 0.], [1., 0.]]))

    def field(z, at_sites):
        grid = PolarField(np.array([0., 1.]), np.asarray(z), 1.)

        def logs(xy, *, native):
            assert native and xy is obs.xy
            return np.log(10.)*np.array(at_sites)
        return SimpleNamespace(observations=obs, field=grid, logs=logs)
    extra = field([[2., 2.], [1., 0.]], [2., 1.])
    single = field([[4., 4.], [1., 2.]], [4., 1.])
    assert templates.share_shape(extra, None, .5) == (extra, 0.)
    assert templates.share_shape(extra, single, 0.) == (extra, 0.)

    def screen(name, owner, grid, data, *, allow_short):
        assert name == owner == templates.EXCESS and data is obs and allow_short
        return grid
    monkeypatch.setattr(templates, "project", screen)
    g, w = templates.share_shape(extra, single, .5)
    assert w == .5
    np.testing.assert_allclose(g.log10_cm, [[2.5, 2.5], [.5, .5]])
    # A common change of scale on the reference cannot change the result.
    shifted = field(single.field.log10_cm + 3., [7., 4.])
    again, _ = templates.share_shape(extra, shifted, .5)
    np.testing.assert_allclose(again.log10_cm, g.log10_cm)
    monkeypatch.setattr(templates, "project", lambda *a, **kw: None)
    assert templates.share_shape(extra, single, .5) == (extra, 0.)
