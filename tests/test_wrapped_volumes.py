"""Physical area, source provenance and tail accounting in the public volume workflow."""

import json

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box, Polygon
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.thickness_area.classical_thinning import Power
from src.empirical_isopach.thickness_area.contours import rank_table, select_ranks, superlevels
from src.empirical_isopach.thickness_area.estimates import fit_band
from src.empirical_isopach.thickness_area.source_geometry import moments, prepare, station_partition
from src.empirical_isopach.visualization.deposit_field import PolarField


def test_complete_superlevel_counts_disconnected_ring_and_central_patch():
    r = np.linspace(0, 10, 201)
    profile = np.interp(r, [0, 2, 4, 6, 8, 10], [1, 0, -1, 0, 1, 0])
    field = PolarField(r, np.repeat(profile[:, None], 32, axis=1), 1.17)
    area, enclosed, total = superlevels(field, [1.0, 10**0.5, 100.0])
    np.testing.assert_allclose(
        area, np.pi * np.array([4.0 + 100.0 - 36.0, 1.0 + 81.0 - 49.0, 0.0]), atol=1.0e-10
    )
    assert 0 < enclosed[1] < enclosed[0] < total and enclosed[2] == 0
    uniform = PolarField(r, np.ones_like(field.log10_cm), field.axis)
    area, entered, total = superlevels(uniform, [10.0])
    np.testing.assert_allclose(area, np.pi * 100.0)
    np.testing.assert_allclose(entered, total)
    np.testing.assert_allclose(total, np.pi * 100 * 10e-5)


def test_all_laws_add_the_same_source_excess_once_and_recover_exponential_tail():
    x = np.linspace(20, 110, 12)
    t = 100 * np.exp(-0.025 * x)
    core = 2e-5 * 100 / 0.025**2 * (1 - np.exp(-0.025 * x) * (1 + 0.025 * x))
    band = pd.DataFrame(dict(sqrt_area_km=x, thickness_cm=t, enclosed_regional_km3=core)).iloc[::-1]
    zero, _, diag = fit_band(band, 800.0, 0.0)
    rows, _, _ = fit_band(band, 800.0, 4.25)
    truth = 2e-5 * 100 / 0.025**2 * (1 - np.exp(-20.0) * 21)
    assert zero[0]["segments"] == 1 and len(diag["identifiable_counts"]) == 6
    assert zero[0]["volume_km3"] == pytest.approx(truth, rel=1.0e-12)
    for a, b in zip(zero, rows, strict=True):
        for key in ("volume_km3", "whole_profile_km3"):
            assert b[key] - a[key] == pytest.approx(4.25)
        assert b["distal_km3"] == a["distal_km3"]
    assert Power(2.0, 0.0, 2.0).integral(2.0, 64.0) == pytest.approx(2e-5 * 4 * np.log(32))
    assert np.isinf(Power(2.0, 0.0, 2.0).integral(2.0))


def test_rank_screen_rejects_single_location_ambiguous_bound_and_separated_runs():
    r = np.linspace(0, 10, 65)
    field = PolarField(r, np.repeat(((5 - r) / 4)[:, None], 64, axis=1), 1.0)
    xy = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0, 1.0], [9, 0], [-9, 0], [0, 9], [0, -9]])
    obs = Observations(
        xy,
        np.log([4, 4, 4, 0.5, 0.2, 0.2, 0.2, 0.2]),
        [0, 0, 0, 1, 0, 0, 1, 0],
        np.zeros(8),
        np.arange(2, 10),
        lower_censored=[0, 0, 0, 1, 0, 0, 0, 0],
        interval_log_upper=[np.nan] * 3 + [np.log(5)] + [np.nan] * 4,
    )
    ranks, _, _ = rank_table(field, obs)
    at_one = ranks[ranks.thickness_cm == 1].iloc[0]
    assert (at_one.thicker_sites, at_one.thinner_sites) == (2, 4)
    assert "5" not in at_one.thicker_row_ids.split() and "5" not in at_one.thinner_row_ids.split()
    assert not len(select_ranks(ranks, 0.5))
    table = pd.DataFrame(
        dict(
            thicker_sites=[3] * 11,
            thinner_sites=[3] * 11,
            area_refinement=[0] * 11,
            area_km2=np.arange(15, 4, -1),
            perimeter_in_hull=[0.9] * 5 + [0.1] + [0.9] * 5,
            reaches_earth_rim=[False] * 11,
        )
    )
    np.testing.assert_array_equal(select_ranks(table, 0.5), [6, 7, 8, 9, 10])
    np.testing.assert_array_equal(select_ranks(table, 0.0), np.arange(11))


def test_ring_fissure_moments_and_phase_metadata(tmp_path):
    outer = box(-4.0, -2.0, 4.0, 2.0)
    centre, cov = moments(outer)
    np.testing.assert_allclose(centre, [0, 0])
    np.testing.assert_allclose(cov, np.diag([16 / 3, 4 / 3]))
    hole = box(-2, -1, 2, 1)
    _, hcov = moments(Polygon(outer.exterior.coords, [hole.exterior.coords]))
    np.testing.assert_allclose(hcov, (32 * np.array(cov) - 8 * np.diag([4 / 3, 1 / 3])) / 24)
    path = tmp_path / "source.geojson"
    p = dict(
        event="test",
        target_phase="primary fall unit",
        source="mapped field trace",
        basis="active-ring",
        vent_lonlat=[0, 0],
    )
    feature = dict(
        type="Feature",
        properties=p,
        geometry=dict(type="LineString", coordinates=[[0, 0], [0.04, 0], [0.04, 0.02], [0, 0.02], [0, 0]]),
    )
    meta = dict(vent_lonlat=[0, 0], input_sha256="example")
    data = Observations([[0, 0], [70, 0]], [0.0, 1.0], [False, False], [0.0, 0.0], [2, 3])

    def read():
        path.write_text(json.dumps(feature))
        return prepare(path, meta, data)

    source = read()
    assert source["area_km2"] == pytest.approx(9.85, rel=0.02)
    assert station_partition(data, source)[1].tolist() == [True, False]
    feature["geometry"]["coordinates"].pop()
    with pytest.raises(ValueError, match="closed trace"):
        read()
    p.update(basis="active-fissure", corridor_half_width_km=0.3)
    with pytest.raises(ValueError, match="width source"):
        read()
    p["width_source"] = "published cross-section"
    assert read()["area_km2"] > 0
    p["target_phase"] = ""
    with pytest.raises(ValueError, match="target_phase"):
        read()


def test_registered_volume_records_are_tied_to_native_mesh():
    from benchmarks.wrapped_angular.volume_replay import verify_volumes
    from src.empirical_isopach.core.catalog import datasets

    for record in datasets():
        verify_volumes(record)
