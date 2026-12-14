"""Recheck event brackets, population accounting and every published comparison."""

from csv import DictReader
from decimal import Decimal as D, localcontext

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular.enco_convex import TOL, LOG_TOL
from benchmarks.wrapped_angular.enco_convex_check import finite, geometry, matched, rare
from benchmarks.wrapped_angular.enco_convex_study import EXACT, HISTORY, STUDIES, controls
from benchmarks.wrapped_angular.enco_moments import thresholds
from src.empirical_isopach.core.earth import EarthDomain


ROOT = STUDIES/"enco-convex-events"
LEVELS = thresholds(EarthDomain.wgs84(0.))


def read(slug, name):
    frame = pd.read_csv(ROOT/(name+".csv"))
    assert set(frame.slug) == set(HISTORY)
    part = frame[frame.slug == slug]
    digest, packet = HISTORY[slug][:2]
    assert set(part.input_sha256) == {digest} and set(part.posterior_sha256) == {packet}
    return part


@pytest.mark.parametrize("operation", (matched, rare, finite, geometry))
def test_control_replay(operation):
    old = pd.read_csv(ROOT/(operation.__name__+".csv"))
    actual = pd.DataFrame(operation())
    pd.testing.assert_frame_equal(old, actual, rtol=TOL, atol=TOL, check_dtype=False)


@pytest.mark.parametrize("slug", HISTORY)
def test_historical_labels_means_and_earlier_ceiling(slug):
    check, prior = controls(slug)
    control = read(slug, "ratio-checks")
    assert len(control) == 1 and control.comparisons.item() == 288
    assert 0. <= control.max_abs_log_residual.item() <= TOL
    assert control.population.item() in EXACT and np.isclose(control.threshold_km3.item(), LEVELS).any()
    assert control.method.item() in set(read(slug, "bounds").method)
    verified = read(slug, "checks")
    assert len(verified) == 1
    for name in ("refined", "retained", "assignments", "assignment_hash", "zero_weights"):
        assert verified[name].item() == check[name]
    assert verified.max_beta_error.item() < LOG_TOL and verified.weight_total_variation.item() < TOL
    groups = read(slug, "groups")
    np.testing.assert_array_equal(groups.group, np.arange(256))
    assert (groups.retained >= groups.occupied).all()
    assert ((groups.unresolved+groups.fallback+groups.capped) <= groups.retained).all()
    assert groups.log_excursion.max() <= LOG_TOL and groups.mass_error.max() <= TOL
    assert groups.shift_gap.min() >= 0.
    active = groups[groups.retained > groups.unresolved]
    assert (active.shift_gap <= 2.*active.entropy_radius+LOG_TOL).all()
    pop = read(slug, "populations").set_index("population")
    assert tuple(pop.index) == EXACT
    np.testing.assert_array_equal(pop.components, prior.components)
    np.testing.assert_array_equal(pop.analyzed, [groups.retained.sum()]*3+[groups.occupied.sum()])
    np.testing.assert_array_equal(pop.analyzed+pop.unit_ceiling, pop.components)
    np.testing.assert_allclose(pop.log_lower, prior.log_evidence_lower, atol=TOL, rtol=0.)
    np.testing.assert_allclose(pop.log_upper, prior.log_evidence_upper, atol=TOL, rtol=0.)
    np.testing.assert_allclose(pop.log_ref, prior.log_evidence_order128, atol=TOL, rtol=0.)
    np.testing.assert_allclose(pop.tilted_upper_km3.iloc[2:], prior.upper_2048_km3.iloc[2:], rtol=TOL)
    assert pop.tilted_upper_km3.iloc[:2].isna().all()
    np.testing.assert_allclose(pop.excluded_upper.iloc[0], prior.loc["retained", "lost_upper"],
                               atol=TOL, rtol=0.)
    np.testing.assert_array_equal(pop.excluded_upper.iloc[2:], [0., 0.])


@pytest.mark.parametrize("slug", HISTORY)
def test_robust_probability_ceiling_and_chords(slug):
    pop = read(slug, "populations").set_index("population")
    frame = read(slug, "bounds")
    decisions = read(slug, "decisions")
    key = ["population", "threshold_km3"]
    assert len(decisions) == 16 and not decisions.duplicated(key).any()
    assert len(frame) == 16*18 and not frame.duplicated([*key, "method"]).any()
    chords = frame.method.str.contains("_chord")
    assert chords.sum() == 16*4
    np.testing.assert_array_equal(chords, frame.target.eq("implicit-ceiling chord"))
    assert frame.robust.between(0., 1.).all() and frame.simple.between(0., 1.).all()
    assert (frame.log_robust <= frame.log_simple+TOL).all()
    np.testing.assert_allclose(np.exp(frame.log_robust), frame.robust, rtol=1.e-9, atol=1.e-300)
    np.testing.assert_allclose(np.exp(frame.log_simple), frame.simple, rtol=1.e-9, atol=1.e-300)
    assert (frame.loc[~chords, "unresolved_chords"] == 0).all()
    for name in EXACT:
        block = frame[frame.population == name]
        record = pop.loc[name]
        assert block.prefix_blocks.between(0, record.analyzed+int(record.unit_ceiling > 0)).all()
        assert block.unresolved_chords.between(0, record.analyzed).all()
        results = block.pivot(index="threshold_km3", columns="method", values="robust")
        current = decisions[decisions.population == name].set_index("threshold_km3")
        np.testing.assert_allclose(results.index, LEVELS, rtol=1.e-12)
        np.testing.assert_allclose(current.index, LEVELS, rtol=1.e-12)
        assert np.all(np.diff(results.to_numpy(), axis=0) <= TOL)
        assert (results.min(axis=1) >= record.excluded_upper-TOL).all()
        for mode in ("cells", "vertices"):
            def column(key):
                return results[mode+"_"+key].to_numpy()
            chain = ["chord50", "chord25", "combined25", "combined50", "orders", "first"]
            assert np.all(np.diff(np.array([column(k) for k in chain]), axis=0) >= -TOL)
            for step in ("25", "50"):
                assert (column("combined"+step) <= column("tangent"+step)+TOL).all()
            assert (column("tangent25") <= column("tangent50")+TOL).all()
        np.testing.assert_allclose(current.label_tilted, results.tilted)
        np.testing.assert_allclose(current.cells, results.cells_combined25)
        np.testing.assert_allclose(current.vertices, results.vertices_combined25)
        np.testing.assert_allclose(current.combined, results.combined)
        assert (current.combined <= current[["label_tilted", "cells", "vertices"]].min(axis=1)+TOL).all()
        np.testing.assert_allclose(current.best, np.minimum(current.earlier_markov, current.combined))
        np.testing.assert_array_equal(current.percentile_975,
                                      np.where(current.best < .025-TOL, "at most", "unresolved"))


def decimal_rows(study, name, slug):
    with (STUDIES/study/(name+".csv")).open(encoding="utf-8", newline="") as stream:
        rows = [r for r in DictReader(stream) if r["slug"] == slug and r["population"] in EXACT]
    assert {r["input_sha256"] for r in rows} == {HISTORY[slug][0]}
    return rows


@pytest.mark.parametrize("slug", HISTORY)
def test_earlier_markov_and_decisions_from_saved_aggregate_evidences(slug):
    """Recover deleted mass by differencing nested sums independently in decimal."""
    earlier = {r["population"]: r for r in decimal_rows("enco-huilo", "populations", slug)}
    groups = {r["population"]: r for r in decimal_rows("enco-convex-events", "populations", slug)}
    assert set(groups) == set(earlier) == set(EXACT)
    choices = decimal_rows("enco-convex-events", "decisions", slug)
    assert len(choices) == 16
    with localcontext() as ctx:
        ctx.prec = 50
        for row in choices:
            name = row["population"]
            threshold = D(row["threshold_km3"])
            upper = D(groups[name]["log_upper"]).exp()
            versions = []
            for k in EXACT[max(1, EXACT.index(name)):]:
                removed = upper-D(groups[k]["log_upper"]).exp()
                kept = D(groups[k]["log_lower"]).exp()
                assert removed >= 0 and kept > 0
                u = D(earlier[k]["best_upper_km3"])*(1+D("1e-12"))
                versions.append((removed+kept*min(1, u/threshold))/(removed+kept))
            assert abs(min(versions)-D(row["earlier_markov"])) < D("1e-11")
    expected = (6, 16) if slug == "mocho-huilo" else (12, 12)
    before = sum(D(r["earlier_markov"]) < D(".025") for r in choices)
    after = sum(r["percentile_975"] == "at most" for r in choices)
    assert (before, after) == expected
    if slug == "mocho-huilo":
        assert all(D(r["best"]) < D(".01") for r in choices)
    else:
        assert all(D(r["best"]) > D(".025") for r in choices if D(r["threshold_km3"]) == 100)


def test_post_hoc_huilo_tail_share_of_mean_at_one_million():
    """A mean floor and three survival ceilings from the same law are essential."""
    slug = "mocho-huilo"
    first = decimal_rows("enco-huilo", "populations", slug)
    later = decimal_rows("enco-convex-events", "decisions", slug)
    labels = {r["population"]: r for r in decimal_rows("enco-convex-events", "populations", slug)}
    ceilings = {(r["population"], D(r["threshold_km3"])): D(r["best"]) for r in later}
    controls = {
        # Rounded down mean, rounded up tails, rounded down share and tail conditional mean.
        "full": (26121, ".0095519", ".000050097", ".000032585", ".9906", 795_000_000),
        "prefix": (10514, ".0095423", ".00004035", ".000022837", ".9777", 451_000_000),
        "retained": (6017, ".0095222", ".000020046", ".0000025318", ".9644", 2_290_000_000),
    }
    target = 1_000_000
    for key, (floor, a, b, p, share, conditional) in controls.items():
        group = next(r for r in first if r["population"] == key)
        assert group["components"] == labels[key]["components"]
        for end in ("lower", "upper"):
            assert abs(D(group["log_evidence_"+end])-D(labels[key]["log_"+end])) < D("1e-11")
        assert D(group["lower_km3"]) > floor
        assert all(ceilings[key, t] < D(u) for t, u in zip((100, 10000, target), (a, b, p), strict=True))
        capped = 100+9900*D(a)+(target-10000)*D(b)
        assert capped < floor
        assert 1-capped/floor > D(share)
        assert target+(floor-capped)/D(p) > conditional
