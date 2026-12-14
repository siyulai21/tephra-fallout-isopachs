"""Review the complete frozen vent receipts without loading any historic packet."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from benchmarks.wrapped_angular.enco_vent import DISTANCES, FACTORS, INNER, OUTER, TOL, TOL_DERIVATIVE
from benchmarks.wrapped_angular.enco_vent_log import CUTOFF, KEYS as LOG_KEYS
from benchmarks.wrapped_angular.enco_vent_study import ARCHIVED, CLASSES, PRIOR, RAY_COLS, SCALES, STATS
from src.empirical_isopach.models.wrapped_angular import geometry as geo


STUDIES = Path(__file__).resolve().parents[1]/"comparisons/wrapped-angular-covariance"
VENT = STUDIES/"enco-vent"
KEYS = ["slug", "population", "mode"]


def test_frozen_geometry_and_coefficient_support():
    historical = pd.read_csv(STUDIES/"enco-tail/posterior-tails.csv", usecols=[
        "slug", "input_sha256", "posterior_sha256", "components"]).drop_duplicates().set_index("slug")
    index = pd.read_csv(STUDIES/"enco-radial-prior/surveys.csv").set_index("slug")
    context = pd.read_csv(VENT/"context.csv").set_index("slug")
    assert len(context) == 29 and set(context.index) == set(historical.index)
    pd.testing.assert_frame_equal(context.loc[historical.index, historical.columns], historical)
    np.testing.assert_array_equal(context.rows, index.loc[context.index].rows)
    np.testing.assert_allclose(context.support, index.loc[context.index].support, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(context.inner_disk_km, index.loc[context.index].inner_radius_km,
                               atol=1.e-12, rtol=0.)
    counts = context[[f"within_{r:g}km" for r in DISTANCES]].to_numpy()
    assert (counts >= 0).all() and (np.diff(counts, axis=1) >= 0).all()
    assert np.all(counts[:, -1] <= context.rows)
    np.testing.assert_array_equal(counts > 0, context.nearest_km.to_numpy()[:, None] <= DISTANCES)
    assert context.min_cholesky_diagonal.min() > 0.
    assert (context.groups >= 1).all() and (context.groups <= 256).all()
    assert (context.zero_weight_components >= 0).all() and (context.zero_weight_components < context.components).all()
    for col in [x for x in context if x.endswith("_error")]+["covariance_asymmetry"]:
        assert (context[col] <= TOL).all() and (context[col] >= 0.).all()


def test_local_classification_all_four_scales_and_zero_mass_cases():
    context = pd.read_csv(VENT/"context.csv").set_index("slug")
    rows = pd.read_csv(VENT/"local.csv")
    assert len(rows) == 29*4*5 and not rows.duplicated(KEYS+["scale_km"]).any()
    assert set(context.index) == set(rows.slug)
    assert set(rows.population) == {PRIOR, ARCHIVED}
    assert set(rows.loc[rows.population == ARCHIVED, "mode"]) <= {geo.CROSSWIND_POLAR, geo.LOCAL_DIRECTION}
    assert (rows["mass"] >= 0.).all()
    represented = rows[rows.mass > 0.]
    missing = rows[rows.mass == 0.]
    assert np.isfinite(represented[CLASSES]).all().all() and missing[CLASSES].isna().all().all()
    assert (represented[CLASSES] >= 0.).all().all()
    np.testing.assert_allclose(represented[CLASSES].sum(axis=1), 1., atol=1.e-12, rtol=0.)
    for (slug, population, mode), part in rows.groupby(KEYS):
        np.testing.assert_array_equal(part.scale_km, [*SCALES, 0.])
        a = part.iloc[:-1]
        total = part.iloc[-1]
        np.testing.assert_allclose([a.mass.sum(), total.mass], 1., rtol=1.e-12)
        np.testing.assert_allclose(a.mass.to_numpy()@a[CLASSES].fillna(0.).to_numpy(),
                                   total[CLASSES].to_numpy(dtype=float), atol=1.e-12, rtol=0.)
        if population == PRIOR:
            np.testing.assert_allclose(a.mass, .25, rtol=1.e-12)
            default = 0. if mode == geo.TAPERED_ADVECTION else .75
            active = (context.loc[slug, "support"] > 0.) & (a.scale_km > 3.)
            np.testing.assert_allclose(a.gradient, np.where(active, 1., default), atol=1.e-12, rtol=0.)
    prior = rows[rows.population == PRIOR]
    reference = prior[prior["mode"].isin((geo.CROSSWIND_POLAR, geo.LOCAL_DIRECTION))]
    normalized = prior[prior["mode"] == geo.NORMALIZED_TRANSPORT]
    np.testing.assert_array_equal(reference.slug, normalized.slug)
    np.testing.assert_allclose(reference[CLASSES], normalized[CLASSES], atol=1.e-12, rtol=0.)


def test_all_final_contrasts_and_union_brackets():
    rows = pd.read_csv(VENT/"contrasts.csv.gz")
    locations = ["inner_km", "outer_km", "factor"]
    assert len(rows) == 29*4*10*3 and not rows.duplicated(KEYS+locations).any()
    assert (rows[STATS] >= 0.).all().all() and (rows[STATS] <= 1.+1.e-12).all().all()
    rays, lo, hi = rows[RAY_COLS].to_numpy(), rows.any_lower.to_numpy(), rows.any_upper.to_numpy()
    np.testing.assert_allclose(rows.average, rays.mean(axis=1), atol=1.e-12, rtol=0.)
    assert (rays.max(axis=1) <= lo+1.e-12).all() and (lo <= hi+1.e-12).all()
    assert (hi <= rays.sum(axis=1)+1.e-12).all()
    np.testing.assert_array_equal(rows.inner_km, np.tile(np.repeat(DISTANCES[INNER], 3), 29*4))
    np.testing.assert_array_equal(rows.outer_km, np.tile(np.repeat(DISTANCES[OUTER], 3), 29*4))
    np.testing.assert_array_equal(rows.factor, np.tile(FACTORS, 29*4*10))
    assert np.max(np.diff(rows[STATS].to_numpy().reshape(-1, 3, len(STATS)), axis=1)) <= 1.e-12
    identity = rows[rows.population == PRIOR]
    still = identity[identity["mode"].isin((geo.CROSSWIND_POLAR, geo.LOCAL_DIRECTION))]
    normalized = identity[identity["mode"] == geo.NORMALIZED_TRANSPORT]
    np.testing.assert_array_equal(still.slug, normalized.slug)
    np.testing.assert_allclose(still[STATS], normalized[STATS], atol=TOL, rtol=0.)


def test_still_air_leading_signs_and_finite_difference_errors():
    rows = pd.read_csv(VENT/"still.csv")
    assert len(rows) == 29*4*6 and not rows.duplicated(["slug", "scale_km", "reach_km"]).any()
    s, l, u = rows.scale_km, rows.reach_km, rows.support
    np.testing.assert_allclose(rows.log_median_km2, -1.5/s**2-.5/(l*(l+s)), atol=1.e-15, rtol=1.e-12)
    np.testing.assert_allclose(rows.log_mean_km2, rows.log_median_km2+.5*(u*(s-3.)/(3.*s))**2,
                               atol=1.e-14, rtol=1.e-12)
    np.testing.assert_array_equal(rows.mean_sign, np.sign(rows.log_mean_km2))
    checks = pd.read_csv(VENT/"derivatives.csv")
    assert len(checks) == 864
    independent = ["mode", "inner_km", "support", "opposing", "scale_km", "amplitude", "power"]
    assert not checks.duplicated(independent).any()
    expected = (checks.scale_km == 3.) | (checks.support == 0.)
    for name in ("gradient", "curvature", "mean", "mean_2", "mean_10", "median"):
        column = checks[name+"_richardson"]
        np.testing.assert_array_equal(column.notna(), expected if name == "curvature" else np.ones(len(checks), bool))
        assert column.max() < TOL_DERIVATIVE
        assert column.max() < checks[name+"_fine"].max() < checks[name+"_coarse"].max()


def test_underflow_replay_covers_all_small_rows():
    table = pd.read_csv(VENT/"contrasts.csv.gz")
    small = table[table[RAY_COLS].min(axis=1) < CUTOFF].reset_index(drop=True)
    corrected = pd.read_csv(VENT/"small-log.csv")
    assert len(small) == 334 and (small[RAY_COLS] == 0.).sum().sum() == 4976
    assert (small[RAY_COLS].max(axis=1) == 0.).sum() == 309
    pd.testing.assert_frame_equal(corrected[LOG_KEYS], small[LOG_KEYS])
    values = corrected[["log_"+x for x in STATS]].to_numpy()
    assert np.isfinite(values).all() and (values <= 1.e-12).all()
    rays = values[:, :len(RAY_COLS)]
    average, lo, hi = values[:, -3:].T
    np.testing.assert_allclose(average, logsumexp(rays, axis=1)-np.log(len(RAY_COLS)),
                               atol=1.e-12, rtol=1.e-13)
    assert np.all(rays.max(axis=1) <= lo+1.e-10) and np.all(lo <= hi+1.e-10)
    assert np.all(hi <= logsumexp(rays, axis=1)+1.e-10*(1.+np.abs(hi)))
    prior = small[STATS].to_numpy()
    np.testing.assert_allclose(np.exp(values), prior, atol=TOL, rtol=0.)
    valid = prior >= CUTOFF
    np.testing.assert_allclose(values[valid], np.log(prior[valid]), atol=TOL, rtol=0.)


def test_archived_headlines_distinguish_limits_and_finite_events():
    local = pd.read_csv(VENT/"local.csv")
    stored = local[(local.population == ARCHIVED) & (local.scale_km == 0.)].set_index("slug")
    assert (1.-stored.maximum > .558).all()
    np.testing.assert_allclose(stored.loc[["askja-1875", "minoan"], "gradient"], 1., atol=1.e-12, rtol=0.)
    rows = pd.read_csv(VENT/"contrasts.csv.gz")
    archived = rows[rows.population == ARCHIVED].set_index(["inner_km", "outer_km", "factor", "slug"]).sort_index()
    for inner, outer, n_above, n_below in ((0., 1., 8, 14), (1., 3., 7, 11), (3., 10., 7, 16)):
        table = archived.loc[inner, outer, 1]
        assert (table.any_lower > .5).sum() == n_above
        assert (table.any_upper < .5).sum() == n_below
    assert archived.loc[(0., 1., 1, "minoan"), "any_lower"] > .9795
    assert archived.loc[(0., 1., 1, "askja-1875"), "any_upper"] < 1.844e-51
    assert archived.loc[0., 1., 2].any_upper.max() < 2.678e-5
    assert archived.loc[1., 3., 2].any_upper.max() < .0562
    assert archived.loc[(3., 10., 2, "aira-osumi"), "any_lower"] > .68006
