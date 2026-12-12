"""Check radial and angular clipping in the paired review."""

from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular.gradient_review import (
    bearing_support, directional_gaps, paired_summary, sector_volume, shape_rows,
)
from benchmarks.wrapped_angular.gradient_forecast import additions, forecasts
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.visualization.deposit_field import PolarField
from src.empirical_isopach.visualization.deposit_integrals import within_cells


def test_rim_support_is_directional_and_excludes_the_test_locations():
    xy = np.array([[0., 0.], [-2., 0.], [1., 22.], [-50., 0.], [-2., 50.], [50., 0.]])
    rays = list(bearing_support(xy[:3]))
    assert rays[12]["bearing_deg"] == 270.
    assert rays[12]["all_variance"] < 1.e-8 < rays[12]["outside_variance"]
    assert rays[0]["outside_variance"] < rays[8]["outside_variance"]
    folds = {"quadrants-0": ([0, 1, 2], [3, 4, 5])}
    rows = list(directional_gaps(xy, np.arange(len(xy)), folds))
    assert [r["exterior_gap"] for r in rows] == [True, False, True]
    assert [r["rim_only"] for r in rows] == [True, False, False]


def test_forecast_requires_reviewed_independent_additions():
    test = Observations(xy=np.array([[0., 1.], [1., 1.], [2., 3.]]),
                        log_value=np.ones(3), censored=np.zeros(3, bool),
                        log_sd=np.zeros(3), row_ids=np.arange(2, 5))
    train = test.subset(slice(0, 1))
    ids = np.array(["renamed", "old", "new"])
    for bad in ([], ["old"], ["missing"], ["renamed"]):
        with pytest.raises(ValueError):
            additions(train, test, ["old"], ids, bad)
    subset, selected = additions(train, test, ["old"], ids, ["new"])
    assert selected.tolist() == ["new"]
    assert subset.row_ids.tolist() == [4]


def test_prospective_scores_use_old_coordinates_and_one_sided_probabilities(tmp_path, monkeypatch):
    from src.empirical_isopach.models.wrapped_angular import regional
    monkeypatch.setattr(regional, "SCALES", (12.,))
    monkeypatch.setattr(regional, "NOISES", (.9,))
    monkeypatch.setattr(regional, "GEOMETRIES", ((1., 1.),))
    monkeypatch.setattr(regional, "ARCHIVES", ((0., 1., 1.),))
    old, new = tmp_path / "train.csv", tmp_path / "new.csv"
    old.write_text("EvidenceID,Lon,Lat,Vent Lon,Vent Lat,Thickness,Kind,Limit_cm,Reported_lower_limit_cm\n"
                   "a,0.03,0,0,0,40,measurement,,\nb,0,0.03,0,0,20,measurement,,\n"
                   "c,0.05,-0.01,0,0,25,measurement,,\n")
    sha = sha256(old.read_bytes()).hexdigest()
    new.write_text(old.read_text() + "d,-0.02,0,0,0,12,measurement,,12\ne,-0.05,0,0,0,,upper_limit,4,\n")
    with pytest.raises(ValueError, match="Training edition"):
        list(forecasts(new, sha))
    table = pd.concat(forecasts(old, sha, new, ["d", "e"]))
    assert len(table) == 6
    assert table.input_sha256.eq(sha).all()
    assert set(table.kind) == {"minimum", "upper"}
    probability = np.where(table.kind == "minimum", 1 - table.cdf, table.cdf)
    np.testing.assert_allclose(np.exp(-table.negative_log_score), probability, atol=1.e-12)


def test_wedge_partitions_reproduce_map_volume_across_periodic_seam():
    r = np.linspace(0, 100, 120)
    a = np.arange(72) * np.pi / 36
    field = PolarField(r, 1. - r[:, None] * (.04 + .01 * np.sin(a)), 1.)
    start = 5.9
    span = 1.1
    wedge = sector_volume(field, start, span, 0.)
    rest = sector_volume(field, start + span, 2*np.pi - span, 0.)
    assert wedge + rest == pytest.approx(within_cells(field)[0], rel=1e-10)
    constant = PolarField(r, np.ones_like(field.log10_cm), 1.)
    expected = .5 * span * (100**2 - 12**2) * 10 * 1e-5
    assert sector_volume(constant, start, span, 12.) == pytest.approx(expected)


def test_radial_reentry_does_not_inflate_first_crossing():
    z = np.zeros((5, 8))
    z[0] = 2.
    z[3, 4:] = 2.
    field = PolarField(np.arange(5.), z, 1.)
    meta = dict(outer_contour={"level_cm": 1}, inner_contour={"level_cm": 10}, levels_cm=[10.])
    row = next(shape_rows(field, meta))
    assert row["reentry_degrees"] == 180.
    assert row["west_km"] == row["east_km"] == .5
    assert row["hull_deficit"] == pytest.approx(0.)


def test_summary_drops_empty_groups_and_reports_leave_one_out_range():
    rows = []
    for slug, old, new in [("one", 1., 2.), ("two", 3., 1.), ("empty", np.nan, np.nan)]:
        for mode, x in [("crosswind-polar", old), ("source-gradient", new)]:
            rows.append(dict(slug=slug, mode=mode, design="geographic", region="all", measured_negative_log_score=x))
    summary = next(paired_summary(pd.DataFrame(rows)))
    assert summary["cases"] == 2
    assert summary["difference"] == -.5
    assert (summary["drop_one_min"], summary["drop_one_max"]) == (-2., 1.)
