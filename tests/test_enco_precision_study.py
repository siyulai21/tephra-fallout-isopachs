"""Verify archived survey identities, all scalar probes and both width constraints."""

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.enco_filters import STUDIES
from benchmarks.wrapped_angular.enco_precision import (
    MASS_SENSITIVITY, NORMAL_WIDTH, Q, SIGN_GUARD, TOL,
)
from benchmarks.wrapped_angular.enco_precision_study import (
    BEARINGS, FIELDS, LABELS, PREVIOUS, PROBES, RADII, RATIOS, summarize,
)


ROOT = STUDIES/"enco-precision"


def test_complete_setting_inventory_and_verified_covariances():
    reference = pd.read_csv(PREVIOUS).set_index("slug")
    sites = pd.read_csv(STUDIES/"enco-radial-prior/surveys.csv").set_index("slug")
    checks = pd.read_csv(ROOT/"checks.csv").set_index("slug")
    assert len(checks) == 29 and checks.index.is_unique and set(checks.index) == set(reference.index)
    for column in ("rows", "components", "posterior_sha256", "input_sha256", "groups", "zero_weight_components"):
        np.testing.assert_array_equal(checks[column], reference.loc[checks.index, column])
    np.testing.assert_array_equal(checks.distinct, sites.loc[checks.index, "distinct"])
    np.testing.assert_array_equal(checks["mode"], sites.loc[checks.index, "archived"])
    errors = ["geometry_error", "direct_error", "volume_error", "intercept_error", "covariance_error",
              "amplitude_error", "noise_error", "reduction_error"]
    assert checks[errors].min().min() >= 0. and checks[errors].max().max() <= TOL
    assert checks.geometry_error.max() <= 1.e-10 and checks.min_cholesky_diagonal.min() > 0.
    np.testing.assert_allclose(checks.basic_volume_sd, (1./16.+checks.rows*2./.3**2)**-.5, rtol=1.e-12)
    assert (checks.basic_volume_sd*NORMAL_WIDTH <= checks.min_volume_log_width+TOL).all()
    assert (checks.min_volume_log_width <= checks.stored_volume_log_width+TOL).all()
    np.testing.assert_allclose(checks.sample_crossing,
                               np.maximum(checks.stored_volume_log_width-checks.sampled_volume_log_width, 0.),
                               atol=1.e-13, rtol=0.)


def test_every_site_direction_and_ratio_has_both_floors():
    data = pd.read_csv(ROOT/"variables.csv.gz")
    checks = pd.read_csv(ROOT/"checks.csv").set_index("slug")
    assert set(checks.index) == set(data.slug)
    assert not data.duplicated(["slug", "target"]).any()
    assert np.isfinite(data[["min_sd", "min_log_width", "stored_log_width"]]).all().all()
    assert (data.min_sd > 0.).all() and (data.min_log_width <= data.stored_log_width+TOL).all()
    np.testing.assert_allclose(data.min_log_width, data.min_sd*NORMAL_WIDTH, atol=1.e-12, rtol=0.)
    for col in ("min", "stored"):
        np.testing.assert_allclose(data[col+"_factor"], np.exp(data[col+"_log_width"]), rtol=1.e-12)
    np.testing.assert_allclose(data.root_probability, Q, atol=TOL, rtol=0.)
    assert data.root_gap.between(0., TOL).all()
    assert (data.largest_stored_sd+TOL >= data.min_sd).all()
    assert (data.root_radius > 0.).all()
    assert (data.root_radius <= TOL*np.maximum(1., data.stored_log_width)).all()
    # The exact binary64 residual can be smaller than a CSV decimal
    # round trip, so check against a small range around the saved mass.
    delta = np.abs(data.root_probability-Q)+MASS_SENSITIVITY
    def radius(d):
        return np.sqrt(2.*np.pi)*data.largest_stored_sd*d/(1.-Q-d)
    assert (data.root_radius >= radius(delta-2.e-15)).all()
    assert (data.root_radius <= radius(delta+2.e-15)).all()
    assert data.group.between(0, 255).all() and data.min_ties.between(1, 256).all()
    assert (data.loc[data.kind == "volume", "min_ties"] >= 16).all()
    np.testing.assert_allclose(data[list(FIELDS)], np.asarray(LABELS)[data.group], rtol=1.e-12)
    for slug, g in data.groupby("slug"):
        meta = checks.loc[slug]
        np.testing.assert_array_equal(g.target, np.arange(len(g)))
        assert g.kind.value_counts().to_dict() == {
            "site": meta.rows, "vent": 1, "ring": 16*len(RADII), "ratio": 16*len(RATIOS), "volume": 1,
        }
        site = g[g.kind == "site"]
        assert site.fitting_row.is_unique
        assert site[["outer_km", "bearing_deg"]].drop_duplicates().shape[0] == meta.distinct
        assert set(g[g.kind == "ring"].outer_km) == set(RADII)
        ratio = g[g.kind == "ratio"]
        assert set(zip(ratio.inner_km, ratio.outer_km)) == set(RATIOS)
        assert set(ratio.bearing_deg) == set(BEARINGS)
        level = g[g.kind.isin(["ring", "site", "vent"])]
        np.testing.assert_array_equal(level.outer_span == "inside",
                                      level.outer_km.between(site.outer_km.min(), site.outer_km.max()))
        assert (level.min_log_width+TOL >= meta.min_volume_log_width).all()
        assert (level.stored_log_width+TOL >= meta.stored_volume_log_width).all()
        volume = g[g.kind == "volume"].iloc[0]
        np.testing.assert_allclose([volume.min_log_width, volume.stored_log_width],
                                   [meta.min_volume_log_width, meta.stored_volume_log_width], atol=1.e-12, rtol=0.)


def test_angular_extrema_and_all_central_interval_checks():
    data = pd.read_csv(ROOT/"variables.csv.gz")
    for name, computed in summarize(data).items():
        saved = pd.read_csv(ROOT/(name+".csv"))
        pd.testing.assert_frame_equal(saved, computed, atol=1.e-12, rtol=1.e-12, check_dtype=False)
    cols = ["slug", "target"]
    intervals = pd.read_csv(ROOT/"intervals.csv")
    assert len(intervals) == 29*len(PROBES) and not intervals.duplicated(["slug", "probe"]).any()
    assert set(intervals.slug) == set(data.slug) and set(intervals.probe) == set(PROBES)
    paired = data.set_index(cols).loc[intervals.set_index(cols).index]
    for name in ("min_log_width", "stored_log_width"):
        np.testing.assert_allclose(intervals[name], paired[name], rtol=1.e-12)
        assert (intervals.actual_log_width+TOL >= intervals[name]).all()
    np.testing.assert_allclose(intervals.actual_log_width, intervals.high-intervals.low, rtol=1.e-12, atol=1.e-11)
    np.testing.assert_allclose(intervals.cdf_low, .025, atol=TOL, rtol=0.)
    np.testing.assert_allclose(intervals.cdf_high, .975, atol=TOL, rtol=0.)
    assert (intervals[["low_sign_clearance", "high_sign_clearance"]] > SIGN_GUARD).all().all()
    assert intervals.width_radius.between(0., TOL, inclusive="right").all()
    for slug, key in intervals.groupby("slug"):
        group = data[data.slug == slug].set_index("target")
        sites = group[group.kind == "site"].sort_values(["outer_km", "fitting_row"])
        by = key.set_index("probe").target
        assert group.loc[by.vent, "kind"] == "vent"
        rank = [0, (len(sites)-1)//2, -1]
        np.testing.assert_array_equal(by.loc[["nearest", "lower-median", "farthest"]], sites.index[rank])
        radial = group.loc[by.loc[list(PROBES[4:])]]
        assert (radial.bearing_deg == 0.).all()
        np.testing.assert_array_equal(radial.outer_km, [100., 1000., 3., 300.])
        np.testing.assert_array_equal(radial.inner_km.iloc[-2:], [1., 100.])
