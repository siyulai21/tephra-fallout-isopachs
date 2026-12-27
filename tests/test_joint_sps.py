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


def test_component_and_section_joins_match_single_field_before_joint_calibration():
    from src.empirical_isopach.thickness_area.contours import rank_table
    from src.empirical_isopach.thickness_area.terminal import segmented_estimate

    table = case("mazama")
    args = templates.prepare(table, resolution=(161, 240), **scenarios("mazama")["split"])
    free, joint = fit.assemble(table, *args, published_km3=10.)
    assert joint.prior_km3 == 10. and joint.prior_km3 != joint.reference.volume()
    assert 2. * joint.prior_km3 < joint.volume_km3 < free.volume_km3
    assert templates.EXCESS in joint.owners
    extended = set()
    for c in (joint.reference, *joint.components):
        ranks, _, _ = rank_table(c.field, c.observations)
        ref = segmented_estimate(ranks, np.sqrt(np.pi) * c.field.radii[-1])
        if ref is None:
            assert c.terminal["screen"] == "model-slope"
            continue
        if ref["screen"] == "extended-perimeter":
            extended.add(c.name)
        assert c.terminal == ref
    assert templates.EXCESS in extended and len(extended - {templates.EXCESS, "Survey"}) > 0
