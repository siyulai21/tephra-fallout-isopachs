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
