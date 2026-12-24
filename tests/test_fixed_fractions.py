"""Condition on the entire original deposit even at unsampled locations."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import logsumexp

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import PhaseTable, Reading, design
from src.empirical_isopach.models import fractions
from src.empirical_isopach.visualization.deposit_field import PolarField
from src.empirical_isopach.visualization.deposit_integrals import within_cells


def study(rows, names=("A", "B")):
    records = []
    for i, (label, x, y, cm) in enumerate(rows):
        scope = "cumulative_all" if label == "ALL" else "single_phase"
        attribution = "ambiguous" if "|" in label else "certain"
        records.append(Reading(str(i), str(i), label, scope, attribution, (cm,)))
    n = len(rows)
    data = Observations([(x, y) for _, x, y, _ in rows], np.log([r[-1] for r in rows]),
                        np.zeros(n), np.zeros(n), np.arange(n))
    return design(PhaseTable(data, tuple(records), (0., 48.), "toy"), names)


def field():
    earth = EarthDomain.wgs84(48.)
    r = np.r_[0., np.geomspace(.1, earth.rho_max, 60)]
    angles = 2*np.pi*np.arange(48)/48
    z = 2. - np.log10(1. + (r[:, None]/20.)**3) * (1. + .2*np.sin(angles))
    return PolarField(r, z, earth.axis_scale)


DATA = [("A", 3., 2., 20.), ("B", 3., 2., 75.), ("A", -24., 0., 30.),
        ("B", -24., 0., 5.), ("A", 0., 76., .2), ("B", 9., -8., 64.)]


@pytest.mark.parametrize("mode", ["profile", "directional", "anchored", "constant"])
def test_closure_at_unsampled_points_and_on_common_quadrature(mode):
    g = field()
    before = g.log10_cm.copy()
    d = study(DATA)
    m, info = fractions.reconstruct(d, g, mode=mode)
    np.testing.assert_array_equal(g.log10_cm, before)
    xy = np.array([[0., 0.], [6.1, -2.], [-.01, 5.], [210., -99.], [0., -10000.]])
    total = np.log(10.) * g.at_xy(*xy.T)
    log_cm = m.phase_logs(xy, total)
    assert np.all(log_cm < total[:, None])
    np.testing.assert_allclose(logsumexp(log_cm, axis=1), total, atol=1.e-12)
    vol = [r["conditional_km3"] for r in info["phases"].values()]
    assert sum(vol) == pytest.approx(within_cells(g)[0], rel=1.e-12)
    assert all(r["geometry"]["resolved_levels"] > 0 for r in info["phases"].values())
    with pytest.raises(ValueError, match="Earth chart"):
        m.grids(replace(g, axis=.8))
    with pytest.raises(ValueError, match="outside"):
        m.phase_logs([[20000, 0]], [1.])


def test_totals_are_constant_in_the_fraction_likelihood():
    d = study(DATA)
    z = np.log([100., 100., 35., 35., 1., 70.])
    more = study([*DATA, ("ALL", 3500., -23., 2.)])
    for mode in ("directional", "anchored"):
        a = fractions.fit(d, z, mode=mode)
        b = fractions.fit(more, np.r_[z, 12.], mode=mode)
        np.testing.assert_array_equal(a.coefficients, b.coefficients)
        assert (a.centre, a.radius, a.anchor) == (b.centre, b.radius, b.anchor)
    with pytest.raises(ValueError, match="single fixed"):
        fractions.fit(d, np.arange(len(z)))
    with pytest.raises(ValueError, match="total alone"):
        fractions.fit(study([("ALL", 1., 0., 3.)]), [2.])
    one = fractions.fit(study([("ALL", 1., 0., 3.)], ("A",)), [2.])
    np.testing.assert_array_equal(one.phase_logs([[2., 1.]], [3.]), [[3.]])


def test_profile_preserves_level_sets_and_anchored_preserves_peak():
    g = field()
    d = study(DATA)
    z = np.log(10.) * g.at_xy(*d.table.data.xy.T)
    m = fractions.fit(d, z, mode="profile")
    levels = np.linspace(-12., 10., 251)
    xy = np.column_stack((10*np.sin(levels), 10*np.cos(levels)))
    a = m.phase_logs(xy, levels)
    np.testing.assert_allclose(a, m.phase_logs(-xy, levels))
    assert np.all(np.diff(a, axis=0) > 0)
    assert np.ptp(a[:, 0]-a[:, 1]) > .1
    anchored = fractions.fit(d, z, mode="anchored")
    default, _ = fractions.reconstruct(d, g)
    np.testing.assert_array_equal(default.coefficients, anchored.coefficients)
    assert default.anchor == fractions.fit(d, z).anchor == anchored.anchor
    # Test the extreme allowed coefficients in opposing directions.
    anchored = replace(anchored, coefficients=np.outer([0., .25, .75, .75], [1., -1.]))
    assert np.all(np.diff(anchored.phase_logs(np.full_like(xy, 200.), levels), axis=0) > 0)
    for part in anchored.grids(g):
        assert np.argmax(part.log10_cm) == np.argmax(g.log10_cm)


def test_unobserved_phase_branches_have_the_same_fit_and_different_tails():
    s = study([("A", 5., 4., 24.), ("A", 2., 2., 55.), ("ALL", 150., 0., .4)])
    g = field()
    lean, report = fractions.reconstruct(s, g, ghost="B", tail_slope=-.9)
    rich, _ = fractions.reconstruct(s, g, ghost="B", tail_slope=.9)
    xy = s.table.data.xy[:2]
    z = np.log(10.) * g.at_xy(*xy.T)
    np.testing.assert_allclose(lean.phase_logs(xy, z), rich.phase_logs(xy, z))
    assert rich.volumes(g)[1] > lean.volumes(g)[1]
    ghost = report["phases"]["B"]
    assert ghost["geological_screen"]["disposition"] == "withhold"
    assert ghost["grid_peak"]["nearest_row"] is None
    assert ghost["direct_locations"] == 0
    assert ghost["geometry"]["resolved_levels"] > 0
    with pytest.raises(ValueError, match="direct"):
        fractions.fit(s, [2., 3., 0.], ghost="A")
    with pytest.raises(ValueError, match="slope"):
        fractions.fit(s, [2., 3., 0.], ghost="B", tail_slope=1.1)


def test_section_discrepancy_retains_interval_floor_and_excludes_ceiling():
    d = study([("A", 2., 1., 60.), ("B", 2., 1., 60.), ("A", 2., 1., 150.)])
    table = d.table
    table.data.censored[1:] = True
    table.data.lower_censored[1] = True
    table.data.interval_log_upper[1] = np.log(100.)
    records = tuple(replace(r, section="pair") if i < 2 else r for i, r in enumerate(table.readings))
    _, report = fractions.reconstruct(design(replace(table, readings=records), d.names), field())
    conflict, = report["section_excess"]
    assert conflict["lower_sum_cm"] == pytest.approx(120.)
    assert conflict["evidence"] == [("0",), ("1",)]


def test_mixture_event_gradient_with_replicates_and_bounds():
    d = study([("A|A+B", 0., 1., 4.), ("A", 0., 2., 5.), ("A", 0., 2., 3.),
               ("A+B", 1., 5., 1.), ("B|ALL", 2., 2., 1.5)], ("A", "B", "C"))
    data = d.table.data
    data.censored[[0, 3]] = True
    data.lower_censored[0] = True
    data.interval_log_upper[0] = np.log(5.)
    data.reported_minimum[1] = True
    start = np.zeros((2, 3))
    fn, _ = fractions._objective(data, d.operators, np.full(5, 2.), data.xy, start, np.ones_like(start))
    p = np.linspace(-.2, .2, 6)
    step = 1.e-6
    expected = [(fn(p+h)[0]-fn(p-h)[0])/(2*step) for h in step*np.eye(6)]
    np.testing.assert_allclose(fn(p)[1], expected, rtol=1.e-6, atol=1.e-7)


@pytest.mark.parametrize("high, low, outcome", [([], [8], "withhold"), ([5], [], "withhold"),
                                                ([5], [8], "inspect")])
def test_witnesses_for_disconnected_structure_and_bends(high, low, outcome):
    footprint = dict(status="resolved", detached=[dict(at_least_level_rows=high)],
                     pockets=[dict(below_level_rows=low)])
    loop = dict(by_scale={"2pct": dict(inward_45=2)})
    screen = dict(disposition="inspect")
    report = dict(geological_screen=screen, contours=[
        dict(level_cm=0.1, footprint=footprint, loop_metrics=[loop]),
        dict(level_cm=1., footprint=dict(status="missing"), loop_metrics=None)])
    fractions._phase_screen(report, 5)
    assert screen["disposition"] == outcome
    assert screen["unwitnessed_highs_cm"] == ([] if high else [0.1])
    assert screen["unwitnessed_lows_cm"] == ([] if low else [0.1])
    assert screen["inspect_sharp_turns_cm"] == [0.1]
    screen.update(disposition="withhold")
    fractions._phase_screen(report, 5)
    assert screen["disposition"] == "withhold"


def test_joint_sparse_fallback_uses_the_sequence_at_unseen_sites():
    from src.empirical_isopach.models import joint

    d = study(DATA, ("A", "B", "ash"))
    g = field()
    with pytest.raises(ValueError, match="insufficient direct"):
        joint.fit(d)
    with pytest.raises(ValueError, match="requires a sequence"):
        joint.fit(d, fixed_total=True)
    with pytest.raises(ValueError, match="separate latent"):
        joint.fit(d, sequence=g, latent_power=1.5)
    m = joint.fit(d, sequence=g, ghost="ash")
    assert m.unsupported == ("A", "B", "ash") and not m.forced
    xy = np.array([[.3, 12.], [-200., 90.]])
    z = g.at_xy(*xy.T) * np.log(10.)
    np.testing.assert_allclose(logsumexp(m.phase_logs(xy), axis=1), z, atol=1e-12)
    np.testing.assert_allclose(m.total_cm(xy), np.exp(z))
    with pytest.raises(ValueError, match="no independent"):
        m.phase_logs(xy, independent=True)
    with pytest.raises(ValueError, match="Earth chart"):
        joint.fit(d, sequence=replace(g, axis=.99))

    class TrainingFit:
        def median(self, points):
            return g.at_xy(*points.T) * np.log(10.)

    live = joint.fit(d, sequence=TrainingFit(), ghost="ash")
    np.testing.assert_allclose(live.phase_logs(xy), m.phase_logs(xy))


def test_joint_preserves_direct_models_and_does_not_hide_fit_errors(monkeypatch):
    from src.empirical_isopach.models import joint

    d = study([(name, i, i*i, 8.-i) for name in ("A", "B") for i in range(6)])

    class Base:
        def median(self, xy):
            return np.ones(len(xy))

    monkeypatch.setattr(joint.gap_thinning, "fit", lambda *_: Base())
    m = joint.fit(d, sequence=field())
    assert isinstance(m, joint.JointField)
    xy = np.array([[1., -2.]])
    np.testing.assert_array_equal(m.phase_logs(xy), joint.fit(d).phase_logs(xy))
    fixed = joint.fit(d, sequence=field(), fixed_total=True)
    assert fixed.forced and not fixed.unsupported
    assert fixed.total_cm(xy)[0] == pytest.approx(10.**field().at_xy(*xy.T)[0])

    def broken(*_):
        raise ValueError("Direct model failed")

    monkeypatch.setattr(joint.gap_thinning, "fit", broken)
    with pytest.raises(ValueError, match="Direct model failed"):
        joint.fit(d, sequence=field())


def test_joint_partition_review_reports_ghost_and_conditional_volume(tmp_path, monkeypatch):
    from src.empirical_isopach.models import joint, joint_review

    g = field()
    d = study(DATA, ("A", "B", "ash"))
    model = joint.fit(d, sequence=g, ghost="ash")
    monkeypatch.setattr(joint_review, "_plate", lambda *a, **kw: None)
    out = tmp_path / "trial"
    report = joint_review.write_review(model, out)
    assert report["partition"]["ghost"] == "ash"
    assert report["total_km3"] == pytest.approx(within_cells(g)[0], rel=1e-12)
    ash = report["phases"]["ash"]
    assert ash["geological_screen"]["disposition"] == "withhold"
    assert not ash["direct_locations"] and not ash["evidence"]
    with np.load(out / "fields.npz") as packet:
        np.testing.assert_array_equal(packet["total_log10_cm"], g.log10_cm)
        z = packet["phase_log10_cm"] * np.log(10.)
        np.testing.assert_allclose(logsumexp(z, axis=0), g.log10_cm * np.log(10.), atol=1e-12)


def test_joint_cli_checks_sequence_identity_and_vent(tmp_path):
    from pathlib import Path
    from src.empirical_isopach.models import joint_review
    from src.empirical_isopach.publication import MODEL

    source = "vesuvius-pollena-472"
    folder = Path(__file__).resolve().parents[1] / "eruptions" / source / "results" / MODEL
    with pytest.raises(ValueError, match="both"):
        joint_review.run(source, ["472_PRIM", "472_ASH"], tmp_path / "new",
                         exclude=["DV472-146-E"], sequence_fit=folder)
    with pytest.raises(ValueError, match="does not match"):
        joint_review._sequence(folder, source, [30., 40.], tmp_path / "new")
    with pytest.raises(ValueError, match="does not match"):
        joint_review._sequence(folder, "tambora", [30., 40.], tmp_path / "new")


def test_pooled_unit_lobes_preserve_direct_readings_and_total():
    from src.empirical_isopach.models import lobes

    rows = [("A", x, y, 20./x) for x in (9., 12., 16., 20., 25., 28.)
            for y in (-2., 0., 2.)] + [("B", 10., 10., 1.)]
    d = study(rows)
    g = field()
    xy = d.table.data.xy
    z = np.log(10.) * g.at_xy(*xy.T)
    m = lobes.fit(d, z, "A", bisector_deg=45., branches=("east", "north"))
    assert m.names == ("east", "north", "B") and m.flanks[0].bands
    ix = d.direct(0)
    pred = m.phase_logs(xy, z)
    np.testing.assert_allclose(logsumexp(pred[ix, :2], axis=1), m.pooled.phase_logs(xy, z)[ix, 0])
    np.testing.assert_allclose(logsumexp(pred[:, :2], axis=1), m.observed_logs(xy, z)[:, 0])
    info = fractions.diagnostics(d, g, m)
    assert info["recombined"]["A"]["direct_locations"] == 18
    for unit in ("east", "north"):
        branch = info["phases"][unit]
        assert branch["direct_locations"] == 0
        assert branch["geological_screen"]["disposition"] == "withhold"
    assert sum(row["conditional_km3"] for row in info["phases"].values()) == pytest.approx(within_cells(g)[0])
    assert sum(m.volumes(g)) == pytest.approx(within_cells(g)[0], rel=1e-12)
    test = np.array([[0., 0.], [0., -50.], [20., 0.]])
    adjusted = m.log_shares(test, np.zeros(3))
    unadjusted = replace(m, flanks=None).log_shares(test, np.zeros(3))
    assert adjusted[0, 0] == pytest.approx(adjusted[0, 1])
    assert adjusted[1, 0] < unadjusted[1, 0]
    np.testing.assert_allclose(adjusted[2], unadjusted[2])
    with pytest.raises(ValueError, match="two new"):
        lobes.fit(d, z, "A", bisector_deg=45., branches=("A", "north"))


def test_joint_lobes_report_keeps_pooled_evidence_separate(tmp_path, monkeypatch):
    from src.empirical_isopach.models import joint, joint_review

    g, d = field(), study(DATA)
    kw = dict(split_lobes=("A", "67.5", "east", "north"))
    with pytest.raises(ValueError, match="fixed total"):
        joint.fit(d, sequence=g, **kw)
    model = joint.fit(d, sequence=g, fixed_total=True, **kw)
    monkeypatch.setattr(joint_review, "_plate", lambda *a, **kw: None)
    folder = tmp_path / "both"
    info = joint_review.write_review(model, folder)
    assert len(info["recombined"]["A"]["evidence"]) == 3
    assert info["phases"]["north"]["evidence"] == []
    assert info["partition"]["opening"]["branches"] == ("east", "north")
    assert info["total_km3"] == pytest.approx(within_cells(g)[0], rel=1e-12)
    with np.load(folder / "fields.npz") as packet:
        assert list(packet["names"]) == ["east", "north", "B"]
        np.testing.assert_array_equal(packet["total_log10_cm"], g.log10_cm)


def test_proximal_term_decays_without_assigning_a_local_ghost():
    rows = [(u, r, 0., cm) for r in (2., 4., 6., 30., 60., 98.)
            for u, cm in (("A", 9. if r < 12 else 2.), ("B", 1. if r < 12 else 8.))]
    d = study(rows, ("A", "B", "ash"))
    z = np.full(len(rows), np.log(10.))
    f = fractions.fit(d, z, ghost="ash", proximal=True)
    assert f.proximal_km == 12.
    assert 0. < f.coefficients[-1, 0] <= np.log(2.)
    assert f.coefficients[-1, 2] == 0.
    xy = np.c_[np.array([0., 12., 120.])*f.earth.axis_scale, np.zeros(3)]
    np.testing.assert_allclose(f._features(xy, z[:3])[:, -1], [1., .5, 1./101.])
    np.testing.assert_allclose(logsumexp(f.phase_logs(xy, z[:3]), axis=1), z[:3])
    # Copies of inner sites and whole-bed readings cannot trigger the extra term.
    sparse = study(rows[:4]*4 + rows[6:] + [("ALL", 5., 0., 10.)])
    values = np.full(len(sparse.operators), np.log(10.))
    assert fractions.fit(sparse, values, proximal=True).proximal_km is None


def test_regional_split_retains_pooled_evidence_and_reports_two_sums():
    from src.empirical_isopach.models import joint, lobes

    rows = [("A", x, y, 10./r) for r in (9., 16., 32., 64.)
            for offset in (-2., -1., 0., 1., 2.) for x, y in ((offset, r), (r, offset))]
    d = study([*rows, ("B", 3., 4., 5.)])
    g = field()
    xy = d.table.data.xy
    z = g.at_xy(*xy.T) * np.log(10.)
    model = joint.fit(d, sequence=g, fixed_total=True, split_lobes=("A", "45", "east", "north"),
                      regional=True, proximal=True)
    m = model.fractions
    assert isinstance(m, lobes.Branches) and all(f.bands for f in m.flanks)
    assert m.pooled.proximal_km == 12.
    assert m.pooled.coefficients[4, 0] >= 0.
    ix = d.direct(0)
    for logs in [m.free_logs(xy, z), model.phase_logs(xy)]:
        np.testing.assert_allclose(logsumexp(logs[ix, :2], axis=1), m.pooled.phase_logs(xy, z)[ix, 0])
    point = np.array([[-140., -140.]])
    total = np.log(model.total_cm(point))
    assert logsumexp(m.free_logs(point, total)) < total[0]
    assert logsumexp(model.phase_logs(point)) == pytest.approx(total[0])
    with pytest.raises(ValueError, match="only for split"):
        joint.fit(d, sequence=g, fixed_total=True, regional=True)
    with pytest.raises(ValueError, match="one flank"):
        joint.fit(d, use_crosswind=True, regional=True)
    with pytest.raises(ValueError, match="fixed total"):
        joint.fit(d, proximal=True)
