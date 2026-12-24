"""Quantitative shape checks supplement the three-scale map review."""

import json

import numpy as np
import pytest
from shapely import Polygon

from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.review import (
    _bend_count, _measure_loop, geometry_summary, support,
)
from src.empirical_isopach.visualization.deposit_field import PolarField


def test_adjacent_samples_and_circular_seam_count_as_one_bend():
    turns = np.array([-45., -40., 90., 125., -58., 60., -47.])
    for i in range(len(turns)):
        rotated = np.roll(turns, i)
        assert _bend_count(rotated, -45.) == 2
        assert _bend_count(rotated, 90.) == 1
    assert _bend_count(np.full(8, 90.), 90.) == 1
    assert _bend_count(np.full(8, 90.), -45.) == 0


def test_nested_thresholds_and_small_loop_flags_get_distinct_denominators():
    # A square and a smaller notched outline. Large-loop-only counts miss the notch.
    sites = np.array([[1., 1.], [3., 2.]])
    ids = np.array([2, 3])
    square = Polygon([[1, 1], [1, -1], [-1, -1], [-1, 1]])
    notch = Polygon([[0, 0], [5, 0], [5, 4], [3, 2], [1, 4], [0, 3]])
    large = _measure_loop(Polygon(np.asarray(square.exterior.coords)*3.), sites, ids)
    small = _measure_loop(notch, sites, ids)
    flipped = _measure_loop(Polygon(list(notch.exterior.coords)[::-1]), sites, ids)
    assert small == flipped
    assert small["hull_loss"] > 0
    assert large["hull_loss"] == 0
    assert large["compactness"] == pytest.approx(np.pi/4)
    summary = geometry_summary([dict(loop_metrics=[large, small]), dict(loop_metrics=[])])
    assert summary["levels"] == summary["loops"] == 2
    assert summary["resolved_levels"] == summary["multi_loop_levels"] == 1
    assert summary["missing_levels"] == 1
    for scale, result in summary["by_scale"].items():
        metrics = small["by_scale"][scale]
        assert metrics["inward_at"]["nearest_row"] == 3
        assert metrics["arc_km"] == pytest.approx(metrics["arc_fraction"] * notch.length)
        assert result["inward_20"] == result["inward_45"] == dict(bends=1, levels=1, main_levels=0)
        assert result["outward_90"] == dict(bends=5, levels=1, main_levels=1)


def test_complete_grid_tracks_detached_contours_missing_levels_and_support():
    r = np.linspace(0, 5., 121)
    theta = np.arange(1000)*np.pi/500  # two radial bearings per perimeter sample on a circle
    x, y = r[:, None]*np.sin(theta), r[:, None]*np.cos(theta)
    # Two smooth components, both split across the north seam.
    field = PolarField(r, np.maximum(1.1 - r[:, None], .5 - np.hypot(x, y-3.)), 1.)
    data = Observations([[0., .8], [0., 2.]], [0., 0.], [False, False], [0., 0.], [2, 3])
    report = support(field, data, {}, [1., 100.])
    json.dumps(report, allow_nan=False)
    row, missing = report["contours"]
    assert row["missed_measured"] == 1
    assert missing["loop_metrics"] == [] and missing["largest_loop_turns"] is None
    assert report["geometry"]["multi_loop_levels"] == 1
    large, small = row["loop_metrics"]
    assert large["area_km2"] == pytest.approx(1.1**2*np.pi, rel=.001)
    assert small["area_km2"] == pytest.approx(.25*np.pi, rel=.01)
    assert row["largest_loop_turns"] == [large["by_scale"][key] for key in ("2pct", "5pct")]
    for turns in large["by_scale"].values():
        assert turns["max_inward_deg"] == 0
        assert turns["max_outward_deg"] == pytest.approx(360 * turns["arc_fraction"], abs=1.e-8)


def test_cut_off_loop_is_unresolved_instead_of_a_zero_bend_observation():
    r = np.linspace(0, 5., 21)
    theta = np.arange(120)*np.pi/60
    field = PolarField(r, 4.5 + np.cos(theta) - r[:, None], 1.)
    data = Observations([[0., 1.]], [0.], [False], [0.], [2])
    report = support(field, data, {}, [1.])
    summary = report["geometry"]
    assert report["contours"][0]["loop_metrics"] is None
    assert summary["unresolved_levels"] == 1
    assert summary["resolved_levels"] == summary["missing_levels"] == 0


def test_review_requires_matching_primary_or_explicit_wrapped_baseline(tmp_path):
    from src.empirical_isopach.models.review import _baseline, review
    from src.empirical_isopach.models.wrapped_angular.packet import FAMILY
    from src.empirical_isopach.publication import MODEL, PROTOCOL
    from src.empirical_isopach.visualization.deposit_field import digest, write_map_grid

    record = {"slug": "toy"}
    meta = {"input_sha256": "accepted"}
    root = tmp_path / "toy" / "results"

    def write(name, sources):
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        grid = folder / "median-grid.npz"
        field = PolarField(np.arange(2.), np.ones((2, 12)), 1.)
        write_map_grid(grid, field, meta, sources)
        receipt = (dict(model=MODEL, protocol=PROTOCOL) if name == MODEL else
                   dict(family=FAMILY, sources_sha256=sources))
        receipt.update(meta, median_grid_sha256=digest(grid))
        (folder / "deposit.json").write_text(json.dumps(receipt))
        return grid

    write(FAMILY, {"posterior.npz": "historical"})
    assert _baseline(record, tmp_path, meta, FAMILY)[1]["baseline"] == "Published wrapped"
    with pytest.raises(FileNotFoundError):
        _baseline(record, tmp_path, meta, None)
    with pytest.raises(ValueError, match="Unknown review baseline"):
        _baseline(record, tmp_path, meta, "../toy")
    write(MODEL, dict(model=MODEL, protocol="stale"))
    with pytest.raises(ValueError, match="protocol"):
        _baseline(record, tmp_path, meta, MODEL)
    grid = write(MODEL, dict(model=MODEL, protocol=PROTOCOL))
    _, receipt = _baseline(record, tmp_path, meta, None)
    assert receipt["baseline"] == "Published Angular Reach + gap and flank thinning" and receipt["baseline_model"] == MODEL
    with pytest.raises(FileExistsError):
        review(record, None, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="catalogue edition"):
        _baseline(record, tmp_path, {"input_sha256": "stale"}, None)
    grid.write_bytes(grid.read_bytes() + b"x")
    with pytest.raises(ValueError, match="catalogue edition"):
        _baseline(record, tmp_path, meta, None)
