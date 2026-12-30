"""Conditional SPS evidence, censoring and publication integrity."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import check_grad

from src.empirical_isopach.core.catalog import data_directory, datasets
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import read_phases
from src.empirical_isopach.core.sections import reduce_sections
from src.empirical_isopach.joint_sps import evidence, fit, templates
from src.empirical_isopach.joint_sps.surveys import scenarios


def points(values):
    n = len(values)
    return Observations(np.arange(2*n).reshape(n, 2), np.log(values), np.zeros(n, bool),
                        np.zeros(n), np.arange(n))


def test_complement_reserves_a_pooled_bed_once():
    ceiling = evidence._ceiling(["x", "y"], {"x": [((0, 1), np.log(5.))]}, 3)
    z = np.log([[1., 2., 3.], [1., 3., 5.]])
    log_amount, gradient = ceiling(z)
    np.testing.assert_allclose(np.exp(log_amount), [8., 9.])
    np.testing.assert_allclose(gradient[0], [0., 0., 3./8.])
    np.testing.assert_allclose(gradient[1], [1./9., 3./9., 5./9.])
    with pytest.raises(ValueError, match="Overlapping"):
        evidence._ceiling(["x"], {"x": [((0, 1), 1.), ((1,), 2.)]}, 3)


def test_pool_and_ambiguous_assignment_have_correct_direction_and_gradient():
    owners = ("A", "B", "C")
    groups = [((0, 1),), ((0,), (1,))]
    op = evidence._block(points([5., 1.]), groups, np.ones(2), [0, 0], None, owners, {}, 1.)
    z = np.log([[4., 3., 11.], [2., .7, .8]])
    score = op(z)[1]
    assert score[0, 0] > score[0, 1] > 0 and score[1, 0] > 0 > score[1, 1]
    np.testing.assert_array_equal(score[:, 2], 0.)
    assert check_grad(lambda x: op(x.reshape(2, 3))[0],
                      lambda x: op(x.reshape(2, 3))[1].ravel(), z.ravel()) < 1.e-5
    np.testing.assert_allclose(op(np.log([[4., 1., 11.], [1., 1., .3]]))[1], 0., atol=1.e-14)


def test_zero_or_negative_remainder_constrains_every_component():
    owners = ("A", "B", templates.EXCESS)
    op = evidence._block(points([5., 5.]), [((0, 1, 2),)]*2, np.ones(2), [0, 0],
                         ["x", "y"], owners, {}, 1.)
    z = np.log([[2., 3., .1], [3., 3., .1]])
    score = op(z)[1]
    assert np.all(score > 0.) and score[1, 2] > score[0, 2]
    assert check_grad(lambda x: op(x.reshape(2, 3))[0],
                      lambda x: op(x.reshape(2, 3))[1].ravel(), z.ravel()) < 1.e-5


def test_a_satisfied_minimum_never_pulls_an_estimate_down():
    d = replace(points([2., 2., 2.]), reported_minimum=np.ones(3, bool))
    op = evidence._block(d, [((0,),)]*3, np.ones(3), [1, 1, 1], ["x", "y", "z"],
                         ("A",), {}, 1.)
    g = op(np.log([[1.], [2.], [5.]]))[1][:, 0]
    assert g[0] < g[1] < g[2] < 0.
    assert not d.censored.any() and d.reported_minimum.all()


def test_reduced_register_matches_every_published_section_and_component():
    from scripts import phase_catalogue
    for record in datasets():
        one = phase_catalogue.load_single(record)
        joint = phase_catalogue.load(record)
        sec = reduce_sections(read_phases(data_directory() / record["phases_file"]))
        assert tuple(r["site_id"] for r in one["rows"]) == sec.ids
        assert one["unbounded"] == list(sec.unbounded)
        assert one["observation_model"] == evidence.POLICY
        assert one["km3"] == pytest.approx(one["quadrature_km3"], rel=1.e-4)
        assert "log_offset" not in one and "baseline_km3" not in one
        if joint:
            assert joint["reference_km3"] == one["km3"]
            assert ("shape_sharing" in joint["update"]) == ("Unassigned" in joint["components"])
        for i, r in enumerate(one["rows"]):
            assert r["completeness"] == sec.completeness[i]
            assert r["evidence"] == " | ".join(sec.evidence[i])
            assert r["fitted_cm"] >= 0.
            if r["completeness"] == "partial":
                assert r["upper_cm"] is None and r["qualifier"] == "lower_limit"
            if joint and r["site_id"] in joint.get("section_fit", {}):
                values = joint["fitted"][r["site_id"]]
                assert joint["component_order"][-1] == "Unassigned"
                np.testing.assert_allclose([sum(values[:-1]), values[-1]], joint["section_fit"][r["site_id"]])


def test_removing_whole_sections_changes_named_reach_and_excess():
    slug = "ilopango-tbj"
    record = next(d for d in datasets() if d["slug"] == slug)
    t = read_phases(data_directory() / record["phases_file"])
    selected = np.array([r.section in {"SM1-P116", "SM1-P118"} for r in t.readings])
    assert selected.sum() == 2
    options = next(iter(scenarios(slug).values()))
    _, single, base, model, _ = evidence.reconstruct(t, resolution=(161, 240), **options)
    _, _, _, omitted, _ = evidence.reconstruct(t.select(~selected), resolution=(161, 240), **options)
    assert model.prior_km3 == single.volume_km3
    assert model.volume_km3 == pytest.approx(sum(model.volumes.values()))
    assert model.owners == omitted.owners
    xy = t.data.xy[selected]
    for owner in ("G", templates.EXCESS):
        j = model.owners.index(owner)
        assert np.all(model.log_components(xy)[:, j] < omitted.log_components(xy)[:, j])
    # Geometry responds independently of the global multiplier.
    j = model.owners.index("G")
    assert np.all(model.components[j].logs(xy) < base.components[j].logs(xy))
    assert model.factor == fit.VOLUME_FACTOR


def test_exported_outer_polygons_reproduce_segmented_areas():
    """Exercise the web geometry after projection, line simplification and rounding."""
    from scripts.phase_catalogue import load, load_single
    from src.empirical_isopach.core.projection import make_laea_transform
    from src.empirical_isopach.publication.segmented import target_root

    tested = set()
    for record in datasets():
        table = read_phases(data_directory() / record["phases_file"])
        forward = make_laea_transform(*table.vent)[0]
        single = load_single(record)
        fields = [("Single", single, single)]
        joint = load(record)
        if joint:
            fields.extend((key, meta, joint["layers"][key]) for key, meta in joint["components"].items())
        for key, meta, layer in fields:
            curve = dict(outer_cm=meta["anchor_cm"], outer_sqrt_area_km=meta["outer_sqrt_area_km"],
                         rate_per_km=meta["rate"])
            for line in layer["lines"]:
                if line["cm"] >= curve["outer_cm"]:
                    continue
                area = 0.
                for path in line["paths"]:
                    # Signed edges also work for paths cut at the meridian.
                    x, y = forward.transform(*np.array(path).T)
                    area += (x[1:] @ y[:-1] - y[1:] @ x[:-1]) / 2.
                expected = target_root(line["cm"], curve)**2
                assert abs(area) == pytest.approx(expected, rel=.001), (record["slug"], key, line["cm"])
                tested.add(key if key in ("Single", "Unassigned") else "Named")
    assert tested == {"Single", "Unassigned", "Named"}


def test_exposure_score_marginalizes_positive_missing_thickness():
    from scipy.integrate import quad
    from scipy.stats import halfnorm, norm
    from src.empirical_isopach.models.footprints import _exposure, LOG2

    # Numerical convolution is independent of the analytic CDF expression.
    for width in (LOG2, .5 * LOG2):
        sd = np.hypot(LOG2, .3)
        z = np.array([-2., 0., 2.])
        cost, gradient = _exposure(z, sd, width)
        density = [quad(lambda r: halfnorm.pdf(r, scale=width) * norm.pdf(v-r, scale=sd),
                        0., np.inf)[0] for v in z]
        np.testing.assert_allclose(np.exp(-cost), density, rtol=1.e-8)
        assert check_grad(lambda x: _exposure(x, sd, width)[0].sum(),
                          lambda x: _exposure(x, sd, width)[1], z) < 1.e-5
        assert gradient[1] < 0. < gradient[2]


def test_floor_survives_reordering_and_joint_calibration():
    from types import SimpleNamespace
    from src.empirical_isopach.models.footprints import FieldEvidence, event

    d = replace(points([1., 1., 1.]), reported_minimum=np.array([True, False, True]))
    sample = FieldEvidence.from_rows(d, [0]).subset([2, 1, 0])
    assert sample.anchor_weight == pytest.approx(8./9.)
    derivative = event(sample, np.zeros(3))[1]
    assert derivative[0] < derivative[2] < derivative[1] == 0.
    assert sample.subtotals == {0}
    # A direct lower limit above the threshold must retain a small negative
    # slope in the joint likelihood, even before any residual is inferred.
    parts = [SimpleNamespace(logs=lambda xy: np.zeros(len(xy)))]
    term = fit._term(d.subset([0]), [((0,),)], parts, np.ones(1))
    assert term(np.array([1.]))[1][0] < 0.
    assert term(np.array([8.]))[1][0] == pytest.approx(0., abs=1.e-12)


def test_interval_support_needs_two_dimensions_and_independent_positions():
    a = np.arange(8) * np.pi / 4.
    xy = np.column_stack([np.cos(a), np.sin(a)]) * np.arange(1, 9)[:, None]
    d = replace(points(np.ones(8)), xy=xy, censored=np.ones(8, bool),
                lower_censored=np.ones(8, bool), interval_log_upper=np.full(8, np.log(2.)))
    assert templates.supported(d)
    assert not templates.supported(d.subset([0, 1, 2, 3, 4, 5, 6, 6]))
    assert not templates.supported(replace(d, xy=points(np.ones(8)).xy))
    assert not templates.supported(replace(d, lower_censored=np.zeros(8, bool),
                                           interval_log_upper=np.full(8, np.nan)))


def test_local_minimum_changes_thinning_without_a_uniform_offset():
    a = np.arange(16) * np.pi / 4.
    r = np.repeat([2., 8.], 8)
    xy = np.column_stack([np.cos(a), np.sin(a)]) * r[:, None]
    amounts = np.repeat([10., 1.], 8)
    d = replace(points(amounts), xy=xy)
    mesh = templates.Mesh(d, 0., (161, 240))
    exact = mesh.one("A", d, [])
    lower = mesh.one("A", replace(d, reported_minimum=np.arange(16) == 8), [])
    fitted, _ = evidence.survey(lower.segmented())
    np.testing.assert_array_equal(fitted.offsets, [0.])
    change = lower.logs(xy, native=True) - exact.logs(xy, native=True)
    assert change[8] > change[12] + .01
    assert np.ptp(change) > .01
