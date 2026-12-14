"""Audit every paired Pollena receipt, including shared exclusions and exact tie behavior."""

from hashlib import sha256
from fractions import Fraction
from itertools import product
from math import factorial, prod

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.enco_filters import STUDIES
from benchmarks.wrapped_angular.enco_pollena_blocks import membership
from benchmarks.wrapped_angular.enco_pollena_fraction_study import (
    BASE, FORECASTS, HOLD, IDENTITY, INPUT, JOINS, LABELS, METRICS, MODES, PANELS, PREVIOUS, RATIOS,
)
from benchmarks.wrapped_angular.enco_pollena_fractions import GRID, LIMIT, NAMES, TOL


DIR = STUDIES/"enco-pollena-fractions"
TRAIN = ["panel", "withholding", "evidence_id"]


def constant(a, b):
    return factorial(a+b-1)//(factorial(a-1)*factorial(b-1))


def test_repeated_component_joins_and_training_shares():
    path = PREVIOUS/"joins.csv"
    assert sha256(path.read_bytes()).hexdigest() == JOINS
    groups, edges = membership(pd.read_csv(path))
    order = ["evidence_id", "source_id", "group", "cluster"]
    pd.testing.assert_frame_equal(pd.read_csv(DIR/"groups.csv"), groups[order])
    pd.testing.assert_frame_equal(pd.read_csv(DIR/"links.csv"), edges, atol=1.e-10, rtol=0.)
    known = groups[groups.group == "complete"].set_index("evidence_id")
    trials = pd.read_csv(DIR/"training.csv").set_index(TRAIN)
    expected = pd.MultiIndex.from_product((PANELS, HOLD, known.index), names=TRAIN)
    assert expected.sort_values().equals(trials.index.sort_values())
    assert trials.reuse.sum() == 56
    for (panel, rule, target), row in trials.iterrows():
        sites = groups if panel == "with_minima" else groups[groups.group == "complete"]
        excluded = sites.cluster == known.loc[target, "cluster"] if rule == "connected" else sites.evidence_id == target
        removed = sites[excluded].evidence_id
        train = known[~known.index.isin(removed)]
        assert len(train) == row.training_pairs and (~excluded).sum() == row.training_rows
        assert target in set(removed) and row.omitted_ids == " ".join(removed)
        assert row.reuse == (rule == "connected" and len(removed) == 1)
        # Independent exact likelihood using an integer score times one common denominator.
        count = len(train)
        full = prod(int(x) for x in train.total_cm)
        main = prod(int(x) for x in train.main_cm)
        ash = prod(int(x) for x in train.ash_cm)
        scores = {k: constant(*k)**count*main**(k[0]-1)*ash**(k[1]-1)*full**(12-sum(k)) for k in GRID}
        maxima = [k for k, v in scores.items() if v == max(scores.values())]
        assert len(maxima) == row.tied_models and row.shapes == " ".join(f"{a},{b}" for a, b in maxima)
        assert row.boundary == any(6 in k for k in maxima)


def test_site_forecasts_replay_and_all_controls():
    assert sha256((PREVIOUS/"forecasts.csv").read_bytes()).hexdigest() == FORECASTS
    rows = pd.read_csv(DIR/"forecasts.csv.gz")
    ordinary = rows[rows.withholding == "site"]
    paired = ordinary[(ordinary.law.isin(("point", "empirical", "threshold", "uniform"))) |
                      (ordinary.law == ordinary.observed_part+"_high")].copy()
    paired["law"] = paired.law.str.replace(r".+_high$", "high", regex=True)
    earlier = pd.read_csv(PREVIOUS/"forecasts.csv")
    a, b = (x.set_index(BASE+["law"]).sort_index() for x in (paired, earlier))
    assert len(a) == len(b) == 2220 and a.index.equals(b.index)
    np.testing.assert_allclose(a[METRICS], b[METRICS], atol=TOL, rtol=0.)
    for col in ("covered_50", "covered_95", "observed_cm", "total_cm"):
        np.testing.assert_array_equal(a[col], b[col])
    control = pd.read_csv(DIR/"replication.csv")
    assert len(control) == 60 and (control[METRICS].abs() <= TOL).all().all()
    checks = pd.read_csv(DIR/"checks.csv")
    assert len(checks) == 60 and not checks.duplicated(BASE+["withholding"]).any()
    site = checks[checks.withholding == "site"]
    assert len(site) == 36 and set(site.position) == {0, 18, 36}
    assert (checks.components == 225792).all() and (checks.target_perturbation_factor == 11.).all()
    for column in ("total_variation", "max_variance_difference", "max_prediction_difference"):
        assert checks[column].between(0., TOL).all()
    for column in ("prediction_error", "log_normalizer_error", "integration_budget"):
        assert site[column].between(0., TOL).all() and checks[column].notna().sum() == 36
    assert (site.nodes > 0).all()


def test_reversal_identity_and_unaffected_sites():
    df = pd.read_csv(DIR/"forecasts.csv.gz")
    empirical = df[df.law == "empirical"].set_index(["panel", "mode", "withholding", "evidence_id"])
    main, ash = (empirical[empirical.observed_part == part].sort_index() for part in ("main", "ash"))
    assert main.index.equals(ash.index) and len(main) == 444
    for prefix in ("p_", "event_"):
        labels = [prefix+k for k in LABELS[:3]]
        np.testing.assert_allclose(main[labels], 1.-ash[labels[::-1]].to_numpy(), atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(main.primary_brier, ash.primary_brier, atol=1.e-13, rtol=0.)
    reuse = pd.read_csv(DIR/"training.csv")
    take = reuse[reuse.reuse].set_index(["panel", "evidence_id"]).index
    by_site = df.set_index(["panel", "evidence_id"])
    by_site = by_site[by_site.index.isin(take)].reset_index()
    left, right = (by_site[by_site.withholding == rule].set_index(BASE+["law"]).sort_index()
                   for rule in HOLD)
    assert left.index.equals(right.index) and len(left) == 56*3*2*8
    pd.testing.assert_frame_equal(left.drop(columns="withholding"), right.drop(columns="withholding"))


def test_all_forecasts_and_recalculated_summary_scores():
    df = pd.read_csv(DIR/"forecasts.csv.gz")
    assert len(df) == 7104 and not df.duplicated(IDENTITY+["evidence_id"]).any()
    assert set(df.input_sha256) == {INPUT}
    empirical = df[df.law == "empirical"]
    assert len(empirical) == 888
    joins = pd.read_csv(PREVIOUS/"joins.csv").set_index("evidence_id")
    known = joins[joins.group == "complete"]
    groups = pd.read_csv(DIR/"training.csv").set_index(TRAIN)
    for name in ("training_rows", "training_pairs", "shapes", "cluster", "omitted_ids", "boundary", "tied_models"):
        np.testing.assert_array_equal(df[name], groups[name].reindex(df.set_index(TRAIN).index))
    parts = np.where(df.observed_part == "main", known.main_cm.reindex(df.evidence_id),
                     known.ash_cm.reindex(df.evidence_id))
    np.testing.assert_array_equal(df.observed_cm, parts)
    np.testing.assert_array_equal(df.total_cm, known.total_cm.reindex(df.evidence_id))
    assert (df.cdf_left <= df.cdf_right).all() and (df.cdf_left >= 0.).all() and (df.cdf_right <= 1.).all()
    continuous = ~df.law.isin(("empirical", "weighted_ratios", "point"))
    np.testing.assert_array_equal(df.loc[continuous, "cdf_left"], df.loc[continuous, "cdf_right"])
    assert df.loc[continuous, "condition"].between(1.-1.e-12, LIMIT).all()
    assert np.isfinite(df.loc[continuous | (df.law == "weighted_ratios"), "log_normalizer"]).all()
    p = df[["p_"+x for x in LABELS]].to_numpy()
    events = 4*df.total_cm.to_numpy()[:, None] > (4*RATIOS).astype(int)*parts[:, None]
    assert np.isfinite(p).all() and np.min(p) >= 0. and np.max(p) <= 1.+1.e-12
    assert np.max(np.diff(p, axis=1)) <= 1.e-11
    np.testing.assert_array_equal(df[["event_"+x for x in LABELS]], events)
    loss = (p-events)**2
    np.testing.assert_allclose(df[["brier_"+x for x in LABELS]], loss, atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(df.primary_brier, loss[:, :3].mean(axis=1), atol=1.e-13, rtol=0.)
    identity = BASE+["withholding"]
    ref = df[df.law == "threshold"].set_index(identity).primary_brier
    matched = ref.reindex(df.set_index(identity).index)
    np.testing.assert_allclose(df.difference_from_threshold, df.primary_brier-matched.to_numpy(),
                               atol=1.e-13, rtol=0.)
    stats = pd.read_csv(DIR/"scores.csv").set_index(IDENTITY)
    assert len(stats) == 192 and stats.index.is_unique
    expected = set(product(PANELS, MODES, HOLD, ("main", "ash"), NAMES))
    assert set(stats.index) == expected
    for key, part in df.groupby(IDENTITY):
        s = stats.loc[key]
        d = part.difference_from_threshold
        assert len(part) == s.sites == 37 and part.cluster.nunique() == s.clusters == 30
        deleted = [d[part.cluster != x].mean() for x in part.cluster.unique()]
        np.testing.assert_allclose([s.mean_brier, s.mean_difference, s.equal_cluster_difference,
                                    s.equal_cluster_brier, s.deletion_min, s.deletion_max],
                                   [part.primary_brier.mean(), d.mean(), d.groupby(part.cluster).mean().mean(),
                                    part.primary_brier.groupby(part.cluster).mean().mean(),
                                    min(deleted), max(deleted)], atol=1.e-13, rtol=0.)
        assert (s.better, s.tied, s.worse) == ((d < 0.).sum(), (d == 0.).sum(), (d > 0.).sum())
        assert (s.covered_50, s.covered_95) == (part.covered_50.sum(), part.covered_95.sum())


def test_ratio_thresholds_versus_observation_and_discrete_coverage():
    """Rebuild every unweighted atom from the source join, then check all mixed laws."""
    pairs = pd.read_csv(PREVIOUS/"joins.csv")
    ref = {}
    for item in pairs[pairs.group == "complete"].itertuples(index=False):
        for arm, part in (("main", item.main_cm), ("ash", item.ash_cm)):
            ref[item.evidence_id, arm] = Fraction(int(item.total_cm), int(part))
    levels = [Fraction(str(x)) for x in RATIOS]
    rows = pd.read_csv(DIR/"forecasts.csv.gz")
    for r in rows.itertuples(index=False):
        target = ref[r.evidence_id, r.observed_part]
        left, right = r.cdf_left, r.cdf_right
        p = [getattr(r, "p_"+label) for label in LABELS]
        for level, survival in zip(levels, p, strict=True):
            if target > level:
                assert survival >= 1.-left-TOL
            elif target < level:
                assert survival <= 1.-right+TOL
            else:
                assert abs(survival+right-1.) < TOL
        if r.law in ("empirical", "point"):
            removed = set(r.omitted_ids.split())
            atoms = [v for (key, arm), v in ref.items() if arm == r.observed_part and key not in removed]
            assert len(atoms) == r.training_pairs
            if r.law == "point":
                atoms = [Fraction(1)]
            n = len(atoms)
            left = Fraction(sum(v < target for v in atoms), n)
            right = Fraction(sum(v <= target for v in atoms), n)
            assert abs(float(left)-r.cdf_left) < 1.e-14 and abs(float(right)-r.cdf_right) < 1.e-14
            for level, survival in zip(levels, p, strict=True):
                assert abs(sum(v > level for v in atoms)/n-survival) < 1.e-14
        for denominator, flag in ((4, r.covered_50), (40, r.covered_95)):
            tail = Fraction(1, denominator)
            if r.law in ("empirical", "point", "weighted_ratios"):
                # If equality is reached at a lower atom, the upper endpoint
                # is already strictly below the target, including in a gap.
                if r.law == "weighted_ratios":
                    assert min(abs(right-float(tail)), abs(left-float(1-tail))) > TOL
                covered = right >= tail and left < 1-tail
            else:
                assert min(abs(right-float(tail)), abs(left-float(1-tail))) > TOL
                covered = right >= tail and left <= 1-tail
            assert covered == flag


def test_ash_weight_reversal_and_share_fit_dependence():
    """The eight complete Saviano profiles occupy one of the 30 scoring groups."""
    data = pd.read_csv(DIR/"forecasts.csv.gz")
    fixed = data[(data.law == "main_high") & (data.observed_part == "ash")]
    for (panel, mode, withholding), cases in fixed.groupby(["panel", "mode", "withholding"]):
        differences = cases.difference_from_threshold
        saviano = cases.cluster == 150
        assert saviano.sum() == 8 and cases.cluster[~saviano].nunique() == 29
        local, other = differences[saviano].mean(), differences[~saviano].mean()
        assert differences.groupby(cases.cluster).mean().mean() < -0.00067
        if panel == "with_minima":
            assert (8*local+29*other)/37 > 0.00126
            assert (local+29*other)/30 < -0.00067
            assert local > 0.011 and other < -0.00149
            if mode == "crosswind-polar" and withholding == "connected":
                np.testing.assert_allclose([local, other], [0.02338840, -0.00150609],
                                           atol=5.e-9, rtol=0.)
        else:
            assert (8*local+29*other)/37 < -0.00240
    for _, rows in pd.read_csv(DIR/"training.csv").groupby("panel"):
        models = rows.pivot(index="evidence_id", columns="withholding", values="shapes")
        changed = models[models.site != models.connected]
        assert set(changed.index) == set(fixed.loc[fixed.cluster == 150, "evidence_id"])
        assert (changed.site == "5,1").all() and (changed.connected == "6,2").all()
