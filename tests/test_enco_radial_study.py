"""Fast historical receipt checks using only files in a current checkout."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from benchmarks.wrapped_angular.enco_radial_prior import CAPS, GEOMETRIES, REACHES, SCALES, TOLERANCE
from benchmarks.wrapped_angular.enco_radial_study import LABELS, LOCATIONS, REFERENCE, wedge_controls
from src.empirical_isopach.core.earth import EarthDomain


ROOT = Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance"
STUDY = ROOT / "enco-radial-prior"
KEYS = ["slug", "scale_km", "amplitude", "power"]
GRIDS = [(s, a, p) for s, (a, p) in product(SCALES, GEOMETRIES)]


def test_radial_study_identity_and_all_positions():
    historical = pd.read_csv(ROOT / "enco-tail/posterior-tails.csv",
                             usecols=["slug", "input_sha256"]).drop_duplicates().set_index("slug")
    index = pd.read_csv(STUDY / "surveys.csv").set_index("slug")
    values = pd.read_csv(STUDY / "profiles.csv.gz")
    stations = pd.read_csv(STUDY / "station-summary.csv")
    checks = pd.read_csv(STUDY / "checks.csv")
    assert len(historical) == 29 and len(index) == 30 and index.index.is_unique
    pd.testing.assert_frame_equal(index.loc[historical.index, ["input_sha256"]], historical)
    assert set(index.index) == {*historical.index, REFERENCE}
    assert index.loc[REFERENCE, "rows"] == 0
    assert (index.loc[historical.index, "distinct"] > 0).all()
    assert (index.distinct <= index.rows).all()
    assert np.all((index.support > 0.) == (index.archived == "local-direction"))
    np.testing.assert_allclose(index[["min_shape_mass", "max_shape_mass"]], 1./96., rtol=0., atol=1.e-15)
    expected = {(name, *grid) for name in index.index for grid in GRIDS}
    assert set(checks.set_index(KEYS).index) == expected and len(checks) == len(expected)
    assert (checks.drop(columns=KEYS+["rows"]).abs() <= TOLERANCE).all().all()
    expected_rows = index.loc[checks.slug, "rows"].to_numpy()+len(LABELS)+len(LOCATIONS)
    expected_rows[checks.slug == REFERENCE] -= len(LOCATIONS)
    np.testing.assert_array_equal(checks.rows, expected_rows)
    station_keys = {k for k in expected if k[0] != REFERENCE}
    assert len(stations) == len(station_keys) and set(stations.set_index(KEYS).index) == station_keys
    np.testing.assert_array_equal(stations.rows, index.loc[stations.slug, "rows"])
    assert set(values.groupby(KEYS).groups) == expected
    for slug, group in values.groupby("slug"):
        locations = LABELS if slug == REFERENCE else [*LABELS, *LOCATIONS]
        assert list(group.location) == locations*len(GRIDS)
        arc = EarthDomain.wgs84(index.loc[slug, "vent_lat"])
        np.testing.assert_allclose(group.radius_km, arc.rho_max*np.sin(group.arc_km/arc.rho_max),
                                   rtol=0., atol=TOLERANCE)
        if slug != REFERENCE:
            nearest = group[group.location == "nearest"]
            np.testing.assert_allclose(nearest.radius_km, index.loc[slug, "inner_radius_km"], atol=1.e-10)
            farthest = group.loc[group.location == "farthest", "arc_km"].iloc[0]
            distance = np.maximum(nearest.arc_km.iloc[0]-group.arc_km, group.arc_km-farthest)
            np.testing.assert_allclose(group.outside_radial_span_km, np.maximum(distance, 0.), atol=1.e-10)


def test_radial_log_normal_contractions_and_mixture_controls():
    x = pd.read_csv(STUDY / "profiles.csv.gz")
    total = x.v_zero+x.v_angular+x.v_local
    np.testing.assert_allclose(total, 2.*x.log_mean_over_median, atol=TOLERANCE)
    np.testing.assert_allclose(total+x.v_vent-2.*x.cov_vent, x.v_increment, atol=TOLERANCE)
    np.testing.assert_allclose(x.log_ratio_of_means, (total-x.v_vent)/2., atol=TOLERANCE)
    np.testing.assert_allclose(x.log_mean_of_ratio, x.v_increment/2., atol=TOLERANCE)
    np.testing.assert_allclose(x.log_median_shift_means+x.log_ratio_of_means, 0., atol=TOLERANCE)
    np.testing.assert_allclose(x.log_median_shift_ratio+x.log_mean_of_ratio, 0., atol=TOLERANCE)
    active = x.v_increment > 0.
    cdf = np.zeros(active.sum())
    for cap in CAPS:
        k = f"cap{int(cap)}_"
        a2 = 2.*np.log(cap)/(2.*np.log(cap)+x.v_increment)
        np.testing.assert_allclose(x[k+"v_angular"], a2*x.v_angular, atol=TOLERANCE)
        np.testing.assert_allclose(x[k+"v_local"], a2*x.v_local, atol=TOLERANCE)
        np.testing.assert_allclose(x[k+"log_mean_of_ratio"], .5*a2*x.v_increment, atol=TOLERANCE)
        assert np.all(x[k+"log_mean_of_ratio"] <= np.log(cap)+TOLERANCE)
        cdf += .5*ndtr(x.mix_log_ratio_halfwidth95[active]/np.sqrt((a2*x.v_increment)[active]))
    np.testing.assert_allclose(cdf, .975, atol=TOLERANCE, rtol=0.)
    for name in ("log_mean_over_median", "log_ratio_of_means", "log_mean_of_ratio"):
        target = np.logaddexp(x["cap2_"+name], x["cap10_"+name])-np.log(2.)
        np.testing.assert_allclose(x["mix_"+name], target, atol=TOLERANCE)
    assert np.all(x.mix_log_mean_of_ratio <= np.log(6.)+TOLERANCE)
    for name in ("v_increment", "log_ratio_of_means", "mix_log_ratio_halfwidth95"):
        np.testing.assert_array_equal(x.loc[x.location == "0km", name], 0.)


def test_still_air_and_archived_wedge_control():
    x = pd.read_csv(STUDY / "still-air.csv.gz")
    assert len(x) == len(GRIDS)*len(REACHES)*len(LABELS)
    assert np.all(x.trend_max_difference <= TOLERANCE)
    assert np.all(x.log_median_ratio <= TOLERANCE)
    assert np.all(x.groupby(KEYS+["reach_km"]).log_median_ratio.diff().dropna() < 0.)
    np.testing.assert_allclose(x.log_ratio_of_means, x.log_mean_of_ratio, atol=TOLERANCE)
    np.testing.assert_allclose(x.centered_means_log_mean_of_ratio, x.log_median_ratio, atol=TOLERANCE)
    selected = x[(x.scale_km == 192.) & (x.amplitude == 2.) & (x.reach_km == 10000.)]
    assert selected.groupby("power").log_ratio_of_means.max().min() > 0.
    for prefix in ("", "cap2_", "cap10_", "mix_"):
        positive = x[x[prefix+"log_mean_of_ratio"] > TOLERANCE]
        assert len(positive.drop_duplicates(KEYS+["reach_km"])) == 60
    for name, actual in zip(("wedge", "sector-checks"), wedge_controls(), strict=True):
        table = pd.read_csv(STUDY / (name+".csv"))
        pd.testing.assert_frame_equal(table, actual, check_dtype=False, atol=1.e-12, rtol=1.e-12)
    original = pd.read_csv(STUDY / "wedge.csv").query("mode == 'archived'")
    assert len(original) == 2 and np.all(original.log_excess > np.log(1.e12))
    np.testing.assert_allclose(original.probability_lower, 1./192., atol=1.e-15, rtol=0.)


def test_equal_survey_and_geometry_summaries():
    table = pd.read_csv(STUDY / "distances.csv")
    stations = pd.read_csv(STUDY / "station-summary.csv")
    x = pd.read_csv(STUDY / "profiles.csv.gz")
    x = x[x.slug != REFERENCE]
    assert len(stations) == 464 and stations.rows.sum() == 59488
    assert np.all(stations.delta_min > 0.) and np.all(stations.half_increment_min > 0.)
    assert round((stations.difference_below*stations.rows).sum()) == 8
    np.testing.assert_allclose(
        stations[["delta_above_2", "delta_above_10", "half_increment_above_2",
                  "half_increment_above_10"]].mean(),
        [.6348, .2345, .5846, .2146], rtol=0., atol=5.e-5)
    assert len(table) == 34 and set(table.combinations) == {232}
    assert not table.duplicated(["location", "amplitude"]).any()
    for r in table.itertuples(index=False):
        sample = x[(x.location == r.location) & (x.amplitude == r.amplitude)]
        assert len(sample) == 232
        assert r.inside_surveys == sample[sample.outside_radial_span_km == 0.].slug.nunique()
        for kind in ("mean_over_median", "ratio_of_means", "mean_of_ratio", "ratio_halfwidth95"):
            for prefix in ("", "cap2_", "cap10_", "mix_"):
                expected = np.median(np.exp(sample[prefix+"log_"+kind]))
                np.testing.assert_allclose(getattr(r, prefix+kind), expected, rtol=1.e-12)
        for cutoff in (2, 10):
            for kind in ("ratio_of_means", "mean_of_ratio"):
                a = sample["log_"+kind]
                assert getattr(r, f"{kind}_over_{cutoff}") == (a > np.log(cutoff)).sum()
                assert getattr(r, f"{kind}_under_1_{cutoff}") == (a < -np.log(cutoff)).sum()
        negative = sample[sample.log_ratio_of_means < -TOLERANCE]
        assert len(negative) == r.delta_negative
        assert np.all(negative.outside_radial_span_km > 0.)
    assert table.groupby("location").delta_negative.sum().loc["1km"] == 38
    assert table.groupby("location").delta_negative.sum().loc["3km"] == 14
    assert table.delta_negative.sum() == 52
