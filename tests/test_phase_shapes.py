"""Separation of phase geometry, disjoint section evidence and volume calibration."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp

from src.empirical_isopach import models
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import PhaseTable, Reading, design
from src.empirical_isopach.core.sections import reduce_sections
from src.empirical_isopach.models import footprints, joint_review, phase_budget
from src.empirical_isopach.visualization import deposit_field


def register():
    # A transect fan, a single other phase, and four unassigned sections.
    xy = np.array([[r, y*r] for y in (-.35, -.1, .1, .35) for r in (3., 8., 16.)]
                  + [[4., 4.], [7., -2.], [7., -4.], [12., 3.], [12., 1.]])
    cm = np.r_[np.tile([20., 6., 1.], 4), 2., 5., 7., 10., 8.]
    indices = np.arange(len(xy))
    data = Observations(xy, np.log(cm), indices >= 15, np.zeros(len(xy)), indices,
                        lower_censored=indices == 15,
                        interval_log_upper=np.where(indices == 15, np.log(12.), np.nan))
    labels = ["A"]*12 + ["B", "local", "undifferentiated", "undifferentiated", "local"]
    rows = tuple(Reading(str(i), f"s{i}", tag,
                         "undifferentiated_distal" if tag == "undifferentiated" else "single_phase",
                         "certain" if i < 13 else "unknown", (cm[i], 12.) if i == 15 else (cm[i],),
                         "complete" if i in (13, 15) else "partial")
                 for i, tag in enumerate(labels))
    return PhaseTable(data, rows, (0., 0.), "synthetic")


def mesh():
    earth = EarthDomain.wgs84(0.)
    r = np.r_[0., np.geomspace(.1, earth.rho_max, 65)]
    return deposit_field.PolarField(r, np.repeat(2. - np.log10(1. + (r[:, None]/20.)**3),
                                                64, axis=1), earth.axis_scale)


def test_unknown_and_partial_constraints_and_no_double_use():
    t = register()
    sec = reduce_sections(t)
    d = design(t, ("A", "B"), undifferentiated_as_total=False)
    assert sec.unbounded == ("s16",)
    (direct, _, _), (caps, _, kind) = phase_budget._events(d, sec, ("A",))
    assert len(direct.xy) == 12 and kind == "cap"
    np.testing.assert_array_equal(caps.row_ids, [13, 15])
    np.testing.assert_allclose(np.exp(caps.log_value), [5., 12.])
    assert caps.censored.all() and not caps.interval.any()
    (_, _, _), (all_obs, _, kind) = phase_budget._events(d, sec, ("A", "B"))
    assert kind == "section"
    assert list(all_obs.row_ids) == [13, 14, 15]
    assert all_obs.reported_minimum.tolist() == [False, True, False]
    assert all_obs.interval.tolist() == [False, False, True]


def test_calibration_cannot_borrow_a_sequence_shoulder_or_invent_a_sparse_map():
    t = register()
    model = phase_budget.fit(t, ("A", "B"), 4.)
    a = mesh()
    b = replace(a, log10_cm=np.roll(a.log10_cm, 13, axis=1) + np.cos(a.angles))
    assert model.withheld == ("B",) and model.names == ("A",)
    g = model.grids(a)["A"]
    np.testing.assert_array_equal(model.grids(b)["A"].log10_cm, g.log10_cm)
    assert (np.diff(g.log10_cm, axis=0) < 0).all()
    assert model.balance(a)["residual_km3"] > 0.
    assert replace(model, reference_km3=1.e-9).balance(a)["residual_km3"] is None
    small = t.select(np.arange(len(t.readings)) >= 9)
    empty = phase_budget.fit(small, ("A", "B"), 4.)
    assert not empty.grids(a) and empty.observed_logs(small.data.xy) == {}
    assert empty.balance(a)["residual_km3"] is None
    weak = replace(t.data, reported_minimum=np.arange(len(t.readings)) < 12)
    assert not footprints.supported(weak.subset(np.arange(12)))


def test_profile_jacobian_convex_sets_and_monotone_tail():
    rng = np.random.default_rng(5821)
    x = np.vstack((np.zeros(2), rng.normal(size=(80, 2))))
    v = np.array([2., -.3, .4, 1., -.6, .3, .8, .5, -.2])
    z, jac = footprints.profile(x, v, derivative=True)
    for i, delta in enumerate(np.eye(9)*1.e-6):
        finite = (footprints.profile(x, v+delta) - footprints.profile(x, v-delta))/2.e-6
        np.testing.assert_allclose(jac[:, i], finite, atol=2.e-9)
    mid = footprints.profile((x[1:]+x[:-1])/2., v)
    assert (mid >= np.minimum(z[1:], z[:-1])).all()
    for a, b in ((-.35, .5), (.35, -1.)):
        y, _ = phase_budget._transform(np.linspace(-100., 100.), np.exp(a), np.exp(b))
        assert np.all(np.diff(y) > 0.)


def test_mixture_uses_all_alternatives_and_one_log_sum():
    t = register()
    row = replace(t.readings[0], phases="A|A+B", scope="phase_subset", attribution="ambiguous")
    d = design(replace(t, readings=(row, *t.readings[1:])), ("A", "B"))
    sec = reduce_sections(t)
    assert 0 not in next(phase_budget._events(d, sec, ("A",)))[0].row_ids
    obs, ops, _ = next(phase_budget._events(d, sec, ("A", "B")))
    assert ops[0] == (("A",), ("A", "B"))
    shapes = [SimpleNamespace(log_cm=lambda xy: np.zeros(len(xy)))]*2
    score = phase_budget._term(obs.subset([0]), ops[:1], ("A", "B"), shapes, np.zeros(2), whole=False)
    value, grad = score(np.zeros(2), np.ones(2), np.ones(2))
    loss, _ = footprints.event(obs.subset([0, 0]), np.log([1., 2.]))
    assert value == pytest.approx(np.log(2.) - logsumexp(-loss))
    assert grad[0, 0] < grad[1, 0] < 0.


def test_run_keeps_pooled_observations_on_the_sum(tmp_path, monkeypatch):
    target = tmp_path / "independent"
    monkeypatch.setattr(models, "wrapped_checks", lambda m: True)
    monkeypatch.setattr(joint_review.joint.parsimonious, "fit", lambda *args: SimpleNamespace(base=None))
    grid = mesh()
    monkeypatch.setattr(deposit_field, "sample_field", lambda *a, **kw: replace(
        grid, axis=EarthDomain.wgs84(a[2]).axis_scale))
    monkeypatch.setattr(joint_review, "_plate", lambda *args, **kw: None)
    names = ("BAB", "LPU", "DAB", "UPU", "CIA")
    with pytest.raises(ValueError, match="from-sections"):
        joint_review.run("mazama", names, target, phase_shapes=True)
    joint_review.run("mazama", names, target, from_sections=True, phase_shapes=True,
                     split_lobes=("LPU", 67.5, "east", "north"))
    result = json.loads((target / "review.json").read_text())
    assert result["base"] == "angular-reach+regional-flanks"
    assert result["withheld"] == ["CIA"]
    assert not result["phases"]["CIA"]["mapped"]
    assert len(result["recombined"]["LPU"]["evidence"]) == 98
    for name in ("north", "east"):
        assert not result["phases"][name]["evidence"]
        assert result["phases"][name]["geological_screen"]["disposition"] == "withhold"
    with np.load(target / "fields.npz") as f:
        assert "CIA" not in f["names"] and "LPU" not in f["names"]
        assert f["phase_log10_cm"].shape[0] == 5 and "sequence_log10_cm" in f


def test_caps_and_tail_gradients_with_interval_limits():
    t = register()
    data = t.data.subset([13, 14, 15, 16])
    operators = [(("A",),)]*len(data.xy)
    shapes = [SimpleNamespace(log_cm=lambda xy: np.log(xy[:, 0]))]
    for whole in (True, False):
        term = phase_budget._term(data, operators, ("A",), shapes, np.array([1.]), whole=whole)

        def objective(params):
            return term(params[:1], np.exp(params[1:2]), np.exp(params[2:]))

        p = np.array([.1, -.1, .2])
        _, gradient = objective(p)
        for j, step in enumerate(np.eye(3)*1.e-6):
            derivative = (objective(p + step)[0] - objective(p - step)[0])/2.e-6
            assert gradient[0, j] == pytest.approx(derivative, abs=1.e-8)


def test_pooled_trough_gradient_is_periodic_and_ignores_flat_sums():
    width = footprints.BEARINGS
    x = np.random.default_rng(602).normal(size=(2, 3*width))
    cost, grad = footprints._saddle(x, 1.5)
    shifted = np.roll(x.reshape(2, 3, width), 11, axis=-1).reshape(x.shape)
    assert footprints._saddle(shifted, 1.5)[0] == pytest.approx(cost)
    assert footprints._saddle(np.zeros_like(x), 1.5)[0] == 0.
    for i in (0, width-1, 2*width):
        step = np.zeros_like(x)
        step[1, i] = 1.e-5
        delta = footprints._saddle(x+step, 1.5)[0] - footprints._saddle(x-step, 1.5)[0]
        assert delta / 2.e-5 == pytest.approx(grad[1, i], abs=1.e-7)


def test_taper_preserves_rank_and_turns_on_below_threshold():
    earth = EarthDomain.wgs84(12.)
    x = np.c_[np.geomspace(.01, 5000., 200), np.zeros(200)]
    shape = footprints.Shape(earth, np.array([4., 1., 2., 1., .2, .2, .3, 0., .3]), 0., False)
    raw = footprints.profile(footprints._chart(x, earth), shape.params)
    fitted = shape.log_cm(x)
    assert np.all(np.diff(fitted) < 0.)
    assert np.all(fitted[raw < 0.] < raw[raw < 0.])
    np.testing.assert_array_equal(fitted[raw >= 0.], raw[raw >= 0.])
