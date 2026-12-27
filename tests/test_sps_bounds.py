"""No eruption-specific exceptions to the conditional SPS budget."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import log_ndtr

from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import PhaseTable, Reading
from src.empirical_isopach.core.sections import reduce_sections
from src.empirical_isopach.joint_sps import bounds, fit
from src.empirical_isopach.joint_sps.templates import EXCESS


def readings(y, minimum=False):
    n = len(y)
    theta = np.arange(n) * 2.4
    xy = np.c_[np.cos(theta), np.sin(theta)] * (1 + np.arange(n)[:, None])
    return Observations(xy, np.log(y), np.zeros(n, bool), np.zeros(n), np.arange(n),
                        reported_minimum=np.full(n, minimum, bool))


def scalar(d, pressure=1.):
    return bounds._block(d, [((0,),)], np.ones(1), np.zeros(1), ["s"], ("Survey",), {}, pressure)


def test_right_censored_survival_is_not_a_target_or_a_cap():
    d = readings([3.], True)
    for at in (-3., 0., 1., 4.):
        z = np.array([[np.log(3.) + np.log(2.) * at]])
        loss, grad = scalar(d, 10.)(z)
        assert loss == pytest.approx(-log_ndtr(at))
        assert grad.item() < 0.
        assert scalar(d.reported_bounds())(z)[0] == pytest.approx(loss)
    assert not d.censored[0] and d.reported_minimum[0]


def test_partial_exposure_is_one_sided_and_range_uses_the_upper_end():
    rows = (Reading("r", "s", "A", "single_phase", "certain", (3.,), "partial"),)
    d = reduce_sections(PhaseTable(readings([3.]), rows, (0., 0.), "test")).data
    assert d.reported_minimum.item()
    z = np.log([[7.]])
    assert scalar(d, 0.)(z)[0] == scalar(d)(z)[0]
    mask = np.array([True])
    d = replace(readings([1.]), censored=mask, lower_censored=mask, interval_log_upper=np.log([4.]))
    assert scalar(d, 0.)(z)[0] == scalar(d)(z)[0]
    assert scalar(d, 0.)(z + 1.)[0] < scalar(d)(z + 1.)[0]


def test_total_pressure_hits_named_and_unassigned_in_proportion_to_thickness():
    def term(strength):
        return bounds._block(readings([1.]), [((0, 1, 2),)], np.ones(1), np.zeros(1),
                             ["s"], ("A", "B", EXCESS), {}, strength)
    z = np.log([[2., 1., 3.]])
    grad = term(1.)(z)[1] - term(0.)(z)[1]
    np.testing.assert_allclose(grad / grad.sum(), [[2/6, 1/6, 3/6]])
    for direction in np.eye(3):
        step = 1.e-5 * direction
        slope = (term(1.)(z + step)[0] - term(1.)(z - step)[0]) / 2.e-5
        assert slope == pytest.approx((term(1.)(z)[1] @ direction).item())


def test_reserved_unit_is_counted_once_even_with_lobes():
    labels = ["s", "t"]
    cap = bounds._ceiling(labels, {"s": [((0, 1), np.log(8.))]}, 4)
    z = np.log([[2., 3., 1., 2.]] * 2)
    budget, shares = cap(z)
    np.testing.assert_allclose(np.exp(budget), [11., 8.])
    np.testing.assert_allclose(shares[0], [0., 0., 1/11, 2/11])
    with pytest.raises(ValueError, match="Overlapping"):
        bounds._ceiling(labels, {"s": [((0, 1), 0.), ((1,), 0.)]}, 2)


def test_budget_projection_and_survival_do_not_count_duplicate_visits_twice():
    class Mock:
        components = ()
        def __init__(self, value):
            self.value = value
            self.components = (type("C", (), {"observations": d})(),)

        def log_components(self, xy):
            return np.full((len(xy), 1), np.log(self.value))

    d = readings([2., 2., 4.])
    d.xy[1] = d.xy[0]
    m = Mock(3.)
    terms = list(bounds._terms(m, None, None))
    np.testing.assert_allclose(terms[0][2], [.5, .5, 1.])
    project = bounds._risk(m, terms, {})
    assert project(Mock(2.5)) == 0.
    assert np.exp(project(Mock(5.))) == pytest.approx(.6)
    assert project(Mock(10.)) is None


def test_minima_only_shape_is_conditional_and_volume_is_bounded():
    d = readings(100. / np.arange(1, 22), True)
    a, info = bounds.fit_survey(d, 5., resolution=(81, 96))
    b, _ = bounds.fit_survey(d.reported_bounds(), 5., resolution=(81, 96))
    assert a is not None and isinstance(b, fit.Joint)
    np.testing.assert_allclose(a.log_total(d.xy), b.log_total(d.xy))
    assert info["status"] == "amount"
    assert 1. < a.volume_km3 / a.components[0].volume() <= 2.
    with pytest.raises(ValueError, match="weight"):
        bounds.survey(a.components[0], pressure=-1.)


def test_joint_projection_keeps_disjoint_packages_and_excess_additive():
    from src.empirical_isopach.core.catalog import data_directory, datasets
    from src.empirical_isopach.core.phases import read_phases
    from src.empirical_isopach.joint_sps import templates
    from src.empirical_isopach.joint_sps.surveys import scenarios

    row = next(d for d in datasets() if d["slug"] == "mazama")
    table = read_phases(data_directory() / row["phases_file"])
    options = dict(resolution=(161, 240), **scenarios(row["slug"])["split"])
    args = templates.prepare(table, **options)
    base = fit.assemble(table, *args)[1]
    candidate, info = bounds.fit_joint(table, **options)
    assert candidate.owners == base.owners and EXCESS in candidate.owners
    assert info["gain"] > 0.
    terms = list(bounds._terms(base, table, args[0]))
    risk = bounds._risk(base, terms, bounds._reserves(table, base.owners))
    assert risk(candidate) == pytest.approx(0.)
    xy = args[0].data.xy
    parts = np.exp(candidate.log_components(xy))
    np.testing.assert_allclose(parts.sum(axis=1), np.exp(candidate.log_total(xy)))
    assert sum(candidate.volumes.values()) == pytest.approx(candidate.volume_km3)


def test_segmented_rate_preserves_core_and_limits_the_log_drop():
    from src.empirical_isopach.joint_sps import review, tail

    d = readings(100. / np.arange(1, 22))
    c = bounds._survey_template(d, 5., (81, 96)).segmented()
    k = c.terminal["rate_per_km"]
    fast = tail._rescale(c, k * np.sqrt(2.))
    z = c.field.log10_cm * np.log(10.)
    assert fast.field is c.field
    np.testing.assert_array_equal(fast.project(z[z >= c.levels[-1]]), z[z >= c.levels[-1]])
    drop = c.project(z) - fast.project(z)
    assert drop.min() >= -1.e-10 and 0. < drop.max() <= np.log(4.) + 1.e-10
    assert fast.volume() < c.volume()
    assert review.quadrature(fast, 0.) == pytest.approx(fast.volume(), rel=2.e-4)
    assert tail._rate(c, fast, 0., c.volume()) == k
    assert tail._rate(c, c, 0., fast.volume()) == k
    target = (c.volume() + fast.volume()) / 2.
    step = tail._rate(c, fast, 0., target)
    assert k < step < k * np.sqrt(2.)
    assert tail._rescale(c, step).volume() == pytest.approx(target)
    with pytest.raises(ValueError, match="decay rate"):
        tail._rescale(c, .9 * k)


def test_tail_shortfall_respects_bounds_and_competing_assignments():
    from src.empirical_isopach.joint_sps import tail

    class Trial:
        components = (None, None)

        def __init__(self, values):
            self.values = values

        def log_components(self, xy):
            return np.log(np.tile(self.values, (len(xy), 1)))

    # Measured, minimum, upper limit, range and structural upper bound.
    mask = np.array([False, True, True, True, False])
    d = replace(readings([4.] * 5), censored=mask, lower_censored=mask & [1, 1, 0, 1, 1],
                interval_log_upper=np.log([np.nan, np.nan, np.nan, 6., np.nan]))
    groups = [((0,), (1,))] * 5
    measure = tail._shortfall(Trial([4., 4.]), [(d, groups, np.ones(5), np.array([0, 0, 0, 0, -1]), None)])
    # Take the worst alternative once. Never score a shortfall on an upper limit.
    assert measure(Trial([2., 4.])) == pytest.approx(3.)
    assert measure(Trial([2., 2.])) == pytest.approx(3.)
    assert measure(Trial([4., 1.])) == pytest.approx(12.)


def test_limited_joint_reduces_growth_without_moving_any_ceiling_up():
    from src.empirical_isopach.core.catalog import data_directory, datasets
    from src.empirical_isopach.core.phases import read_phases
    from src.empirical_isopach.joint_sps import tail, templates
    from src.empirical_isopach.joint_sps.surveys import scenarios

    row = next(d for d in datasets() if d["slug"] == "ilopango-tbj")
    table = read_phases(data_directory() / row["phases_file"])
    args = templates.prepare(table, resolution=(161, 240), **scenarios(row["slug"])["modern"])
    start = fit.assemble(table, *args)[1]
    before, _ = bounds.refine(start, table, args[0])
    after, info = tail.stabilize(start, before, table, args[0])
    assert after.owners == before.owners and EXCESS in after.owners
    np.testing.assert_array_equal(before.offsets, after.offsets)
    assert after.volume_km3 < before.volume_km3
    assert 0. <= info["shortfall"] <= 1.
    xy = args[0].data.xy
    assert np.all(after.log_components(xy) <= before.log_components(xy) + 1.e-10)
    np.testing.assert_allclose(np.exp(after.log_components(xy)).sum(axis=1), np.exp(after.log_total(xy)))
    assert sum(after.volumes.values()) == pytest.approx(after.volume_km3)
    with pytest.raises(ValueError, match="unmodified"):
        tail.stabilize(start, after, table, args[0])


def test_survey_tail_accepts_both_minimum_encodings_and_abstains_without_support():
    from src.empirical_isopach.joint_sps import tail

    d = readings(100. / np.arange(1, 22), True)
    a, _ = tail.fit_survey(d, 5., resolution=(81, 96))
    b, report = tail.fit_survey(d.reported_bounds(), 5., resolution=(81, 96))
    np.testing.assert_array_equal(a.log_total(d.xy), b.log_total(d.xy))
    assert report["tail"]["shortfall"] == 0.
    assert tail.fit_survey(readings([1.]), 5.)[0] is None
