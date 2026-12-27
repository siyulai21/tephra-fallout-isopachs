"""Regression checks for the complete wrapped field, partition and whole-Earth integral."""

from dataclasses import replace
import numpy as np
import pytest
from scipy.stats import norm, t
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import data_directory, resolve_dataset
from src.empirical_isopach.models.wrapped_angular.conditioning import single_event, bounded_normal
from src.empirical_isopach.models.wrapped_angular.geometry import basis, heat_weights
from src.empirical_isopach.models.wrapped_angular.packet import MapView, read, write
from src.empirical_isopach.models.wrapped_angular.fitting import fit, fit_historical, source_for
from src.empirical_isopach.models.wrapped_angular.integrate import integrate
from src.empirical_isopach.models.wrapped_angular.source import student_events
from src.empirical_isopach.models.wrapped_angular.validation import partitions


def four_kinds(geometry="aso-4"):
    d, _ = audited_data(resolve_dataset(geometry))
    # Use a well-observed flank so the finite geometry library is identified
    # even in the reduced-cost regression test.
    n = len(d.xy)
    xy = d.xy.copy()
    east, north = xy.T
    radius = np.hypot(east, north)
    values = np.log(100.0) - 1.35 * np.log1p(radius / 22.0) - 0.003 * (radius - 0.92 * east)
    values[5:7] = [-1.6, 1.2]
    censored = np.zeros(n, bool)
    censored[5:7] = True
    interval = np.zeros(n, bool)
    interval[6] = True
    minimum = np.zeros(n, bool)
    minimum[1] = True
    return replace(
        d,
        log_value=values,
        log_sd=np.full(n, 0.15),
        censored=censored,
        lower_censored=interval,
        interval_log_upper=np.where(interval, 1.65, np.nan),
        reported_minimum=minimum,
    )


def test_periodic_and_antipodal_covariance():
    p = np.array(
        [[0.0, 0.0], [20.0, -50.0], [0.0, 2.0 * 6371.007180918], [0.000001, 100.0], [-0.000001, 100.0]]
    )
    a = basis(p, 1.0, 3.0, 2.0, 2.0)
    b = basis(p, 1.0, 3.0, 2.0, 2.0, "three-harmonic")
    np.testing.assert_allclose((a * a).sum(1), (b * b).sum(1), rtol=1.0e-13)
    assert not a[[0, 2], 8:].any()
    np.testing.assert_allclose(a[-1], a[-2], atol=1.0e-7)
    w = heat_weights(2.0) ** 2
    ref = np.r_[1.0, np.arange(1, 4, dtype=float) ** -4]
    np.testing.assert_allclose([w.sum(), w @ np.arange(9) ** 2], [ref.sum(), ref @ np.arange(4) ** 2])


def test_two_reach_weights_and_spherical_limits():
    from src.empirical_isopach.models.wrapped_angular.geometry import (
        Continuation, FRACTION_WEIGHTS, SHAPES, SOURCE_FRACTIONS, transported_mean,
    )
    from src.empirical_isopach.core.earth import EarthDomain

    axis = EarthDomain.wgs84(0.)
    probes = np.array([[0., 0.], [0., axis.rho_max], [-axis.rho_max, 0.], [5., 10.]])
    pts = probes * [axis.axis_scale, 1 / axis.axis_scale]
    fit = Continuation.from_training("two-reach", pts, axis.axis_scale)
    means = transported_mean(pts, axis.axis_scale, 192., fit)
    assert means.shape == (len(fit.log_shape_prior), len(pts))
    shape = (len(SOURCE_FRACTIONS), 3, len(SHAPES))
    np.testing.assert_allclose(np.exp(fit.log_shape_prior).reshape(shape).sum(axis=(1, 2)), FRACTION_WEIGHTS)
    np.testing.assert_allclose(means[:, 0], np.log(100.))
    np.testing.assert_allclose(means[:, 1], means[:, 2], rtol=1.e-7, atol=1.e-5)
    # An isotropic shape with reach shorter than its core gives the same
    # transport for both components at every fraction and on all bearings.
    short = means.reshape(*shape, len(pts))[:, :, 0]
    np.testing.assert_allclose(short, np.broadcast_to(short[0, 0], short.shape))


def test_event_likelihoods_and_positive_tail_inverse():
    dataset = four_kinds()
    for i in (5, 6):
        d = dataset.subset([i])
        st = single_event(np.array([[0.8]]), np.array([0.6]), d, 0.4)
        sigma = np.sqrt(0.8**2 + 0.4**2 + d.log_sd**2)
        p = norm.cdf((d.log_value - 0.6) / sigma)
        if d.interval[0]:
            p = norm.cdf((d.interval_log_upper - 0.6) / sigma) - p
        np.testing.assert_allclose(st["logz"], np.log(p), rtol=1.0e-11)
    q = bounded_normal(np.array([20.0]), np.array([21.0]), np.array([0.5])).item()
    assert 20 < q < 21
    x = np.array([0.4, 1.0, 2.0])
    hi = np.array([np.nan, np.nan, 2.1])
    np.testing.assert_allclose(
        student_events(x, hi, np.arange(3), 0.2, 0.6),
        [
            t.logpdf((x[0] - 0.2) / 0.6, 4) - np.log(0.6),
            t.logcdf((x[1] - 0.2) / 0.6, 4),
            np.log(t.sf((x[2] - 0.2) / 0.6, 4) - t.sf((hi[2] - 0.2) / 0.6, 4)),
        ],
        rtol=1.0e-10,
    )


@pytest.mark.parametrize("continuation", ["original", "upwind-continuation", "crosswind-scales", "crosswind-polar", "two-reach"])
def test_four_kind_identity_draws_and_integral(tmp_path, continuation):
    d = four_kinds()
    second = replace(d, reported_minimum=np.zeros(len(d.xy), bool))
    a, _, ev, _ = fit(d, 0.0, bound_power=7, continuation=continuation)
    b, _, ev2, _ = fit(second, 0.0, bound_power=7, continuation=continuation)
    xy = np.vstack(([0.0, 0.0], d.xy[:4]))
    np.testing.assert_array_equal(ev["log_score"], ev2["log_score"])
    np.testing.assert_array_equal(a.draws(xy), b.draws(xy))
    np.testing.assert_allclose(a.draws(xy), np.concatenate([a.draws(xy[:2]), a.draws(xy[2:])], axis=-1))
    q = a.quantiles(xy)
    assert np.all(np.diff(q, axis=0) >= 0)
    meta = dict(input_sha256="same", vent_lonlat=[0.0, 0.0])
    path = tmp_path / "posterior.npz"
    write(path, a, meta)
    np.testing.assert_allclose(MapView(read(path, meta), 0.0).central(xy), q[1] / np.log(10.0))
    # The public map renderer must open both model editions and verify the
    # agreement between the signed report and the posterior it draws.
    import json
    from src.empirical_isopach.visualization.deposit_field import digest, open_field
    from src.empirical_isopach.models.wrapped_angular.packet import protocol
    report = {"input_sha256": "same", "protocol": protocol(continuation),
              "artifacts_sha256": {"posterior.npz": digest(path)}}
    (tmp_path / "report.json").write_text(json.dumps(report))
    view, _ = open_field(tmp_path, meta)
    np.testing.assert_allclose(view.central(xy), q[1] / np.log(10.0))
    (tmp_path / "report.json").write_text(json.dumps({**report, "protocol": "different"}))
    with pytest.raises(ValueError, match="protocol"):
        open_field(tmp_path, meta)
    with pytest.raises(ValueError, match="edition"):
        read(path, {**meta, "input_sha256": "different"})
    rules = ((12, 12, 0.5), (14, 16, 0.25))
    va = integrate(a, d.xy, 0.0, rules=rules)
    vb = integrate(b, d.xy, 0.0, rules=rules)
    np.testing.assert_array_equal(va["volumes_km3"], vb["volumes_km3"])
    assert 0 < va["volumes_km3"][0] < va["volumes_km3"][2]


def source_section_experiment(d):
    xy = d.xy.copy()
    xy[:2] = [[0.0, 0.0], [0.6, -0.2]]
    d = replace(d, xy=xy)
    source = dict(area_km2=4 * np.pi, centroid_km=[0.0, 0.0], covariance_km2=np.eye(2))
    record = dict(vent_lonlat=[0.0, 0.0], input_sha256="custom")
    assert source_for(record, d) is None
    value = d.log_value.copy()
    value[:2] += np.log(1000.0)
    before, *_ = fit_historical(d, 0.0, source, bound_power=6, refined_source=False)
    after, *_ = fit_historical(replace(d, log_value=value), 0.0, source, bound_power=6, refined_source=False)
    np.testing.assert_array_equal(before.quantiles(xy[2:]), after.quantiles(xy[2:]))
    return before.quantiles(xy[:1], (0.5,))[0, 0], after.quantiles(xy[:1], (0.5,))[0, 0]


def test_source_sections_cannot_move_exterior():
    source_section_experiment(four_kinds())


def test_source_response_on_original_geometry():
    # The direction of this synthetic vent response depends on the station
    # geometry. Reproduce the original intervention on its fixed 119 sites.
    d = four_kinds(data_directory() / "replay/aso-4-pre-4x-fitting.csv")
    assert len(d.xy) == 119
    before, after = source_section_experiment(d)
    assert after > before


def test_registered_geometry_is_invariant_to_minimum_provenance():
    data, meta = audited_data(resolve_dataset("mazama"))
    explicit = replace(data, reported_minimum=np.zeros(len(data.xy), bool))
    assert source_for(meta, data) == source_for({**meta, "input_sha256": "equivalent CSV"}, explicit)
    assert source_for({**meta, "input_sha256": "other event"}, explicit.subset([0])) is None
    current = resolve_dataset("b-tm")
    data, meta = audited_data(current)
    for design in ("geographic", "quadrants", "distal"):
        for _, tr, te in partitions(data, meta, current, design):
            if tr is not None:
                assert not np.intersect1d(tr.row_ids, te.row_ids).size


def test_independent_volume_normalization_and_joint_fields():
    from src.empirical_isopach.core.earth import EarthDomain
    from src.empirical_isopach.models.wrapped_angular.integrate import joint_volumes

    class Constant:
        source = None
        params = None

        def __init__(self):
            self.regional = self

        def local(self, xy):
            return np.zeros(len(xy), bool)

        def coherent(self, count, seed):
            return lambda xy: np.full((2, count, len(xy)), np.log(7.0))

        def bank(self, xy):
            return self.coherent(4, 1)(xy)

        def quantiles(self, xy, p, **kwargs):
            return np.broadcast_to(np.log([4.0, 7.0, 12.0])[:, None], (3, len(xy)))

    data = four_kinds()
    dep = Constant()
    v = integrate(dep, data.xy, 0.0)
    one_cm = 1.0e-5 * EarthDomain.wgs84(0.0).describe()["surface_area_km2"]
    np.testing.assert_allclose(v["volumes_km3"], one_cm * np.array([4.0, 7.0, 12.0]), rtol=5.0e-6)
    joint = joint_volumes(dep, data, 0.0, counts=(2, 4))
    assert joint["passed"]
    np.testing.assert_allclose(joint["quantiles_km3"], 7 * one_cm, rtol=5.0e-6)


def test_resume_requires_complete_matching_receipts(tmp_path, published_artifacts):
    import json
    from src.empirical_isopach.models.wrapped_angular.report import (
        verified_release,
    )

    from pathlib import Path
    from shutil import copytree
    example = Path(__file__).resolve().parents[1] / "eruptions/tambora/results/wrapped-angular-covariance"
    copytree(example, tmp_path, dirs_exist_ok=True)
    identity = json.loads((tmp_path / "artifacts.json").read_text())["identity"]
    assert verified_release(tmp_path, identity)
    assert not verified_release(tmp_path, {"edition": "other"})
    (tmp_path / "posterior.npz").write_bytes(b"changed")
    assert not verified_release(tmp_path, identity)
    (tmp_path / "artifacts.json").write_text(json.dumps({"identity": identity, "artifacts_sha256": {}}))
    assert not verified_release(tmp_path, identity)
    (tmp_path / "artifacts.json").write_text("{")
    assert not verified_release(tmp_path, identity)


def test_redrawing_three_scales_keeps_the_complete_release_replayable(tmp_path, published_artifacts):
    from pathlib import Path
    from shutil import copytree
    from src.empirical_isopach.core.audit import audited_data
    from src.empirical_isopach.core.catalog import data_directory
    from src.empirical_isopach.models.wrapped_angular.packet import FAMILY
    from src.empirical_isopach.models.wrapped_angular.report import verified_release, write_manifest
    from src.empirical_isopach.visualization import deposit

    data, meta = audited_data(data_directory() / "replay/tambora-1815-fitting.csv")
    folder = tmp_path / FAMILY
    copytree(Path(__file__).resolve().parents[1] / "eruptions/tambora/results" / FAMILY, folder)
    original = deposit.read_json(folder / "artifacts.json")
    receipt = deposit.read_json(folder / "deposit.json")
    half = 2 * receipt["near_half_width_km"]
    receipt["near_bounds_km"] = [-half, -half, half, half]
    updated = deposit.publish_plate(folder, data, meta, "Tambora", receipt)
    write_manifest(folder, original["identity"])
    assert verified_release(folder, original["identity"])
    changed = deposit.read_json(folder / "artifacts.json")["artifacts_sha256"]
    assert {k for k, v in changed.items() if v != original["artifacts_sha256"][k]} == {
        "deposit.json", "deposit.png"
    }
    assert updated["near_half_width_km"] == half
    assert updated["map_views"]["proximal"]["bounds_km"] == receipt["near_bounds_km"]
    if "directional_support" in updated:
        assert updated["directional_support"]["contours"]
    else:
        # Confirm new editions use the same field without changing legacy replay.
        current = dict(updated, directional_support=None)
        fresh = deposit.publish_plate(folder, data, meta, "Tambora", current)
        support = fresh["directional_support"]
        assert support["largest_gap"]["gap_km3"] > 0
        assert [r["level_cm"] for r in support["contours"]] == fresh["full_levels_cm"]
        assert deposit.direction_note(support) in (folder / "README.md").read_text()
        assert fresh["median_grid_sha256"] == updated["median_grid_sha256"]


@pytest.mark.parametrize("remap", [False, True])
def test_isopachs_use_uniform_lines_and_observations_use_plotted_breaks(monkeypatch, remap):
    from dataclasses import replace
    from types import SimpleNamespace

    from matplotlib import pyplot as plt
    from matplotlib.colors import to_rgba_array
    from matplotlib.contour import QuadContourSet

    from src.empirical_isopach.visualization import deposit_maps

    data, meta = audited_data(resolve_dataset("tambora"))
    measured = data.subset(np.flatnonzero(~data.censored)[:7])
    measurements = [.25, .75, 1., 9., 10., 100., 2000.]
    data = replace(measured, xy=np.zeros((7, 2)), log_value=np.log(measurements))
    field = SimpleNamespace(on_grid=lambda x, y: np.add.outer(y, x))
    if remap:
        field = SimpleNamespace(native=field, native_cm=lambda cm: 2 * cm if cm < 10 else cm)
    bounds = np.array([-2., -2., 2., 2.])
    levels = np.array([.5, 1., 10., 100., 1000.])
    palette = deposit_maps.colours(len(levels))
    monkeypatch.setattr(deposit_maps, "draw_relief", lambda *_: ({}, {}))

    fig, ax = plt.subplots()
    try:
        _, view = deposit_maps.panel(ax, field, data, meta, bounds, levels, palette,
                                     levels[1], levels[-2], full=True)
        assert view["visible_levels_cm"] == levels[1:-1].tolist()
        fills = [deposit_maps.UNDER] * 2 + [palette[1]] * 2 + [palette[2]] + [palette[3]] * 2
        np.testing.assert_allclose(ax.collections[1].get_facecolors(), to_rgba_array(fills))
        contour, = [artist for artist in ax.collections if isinstance(artist, QuadContourSet)]
        assert len(set(contour.get_linewidths())) == 1
        np.testing.assert_allclose(contour.levels, np.log10([2 if remap else 1, 10, 100]))
    finally:
        plt.close(fig)
