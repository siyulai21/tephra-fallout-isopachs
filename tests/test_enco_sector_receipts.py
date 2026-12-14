"""Independent reassembly of published Enco disjoint-sector pilot outcomes."""

from itertools import combinations
from math import erfc, exp, fsum, log, sqrt

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.enco_filters import STUDIES
from benchmarks.wrapped_angular.enco_sector_study import DIGEST, LEVELS, MODES, SLUG, verify_history

DIR = STUDIES/"enco-sector-sums"


def read(name):
    ext = ".csv.gz" if name == "labels" else ".csv"
    return pd.read_csv(DIR/(name+ext))


def test_exact_probabilities_and_independent_spatial_quadrature():
    exact = read("exact")
    assert len(exact) == 40 and exact["case"].nunique() == 5
    assert not exact.duplicated(["case", "threshold"]).any()
    assert (exact.lower <= exact.exact+1.e-12).all()
    tight = exact[exact["case"] != "opposite"]
    np.testing.assert_allclose(tight.lower, tight.exact, atol=1.e-12, rtol=0.)
    rare = exact[(exact["case"] == "opposite") & (exact.threshold > 2.)]
    np.testing.assert_allclose(rare.lower*2., rare.exact, atol=0., rtol=2.e-5)
    spatial = read("geometry")
    assert len(spatial) == 48 and set(spatial.power) == {1, 2}
    assert set(spatial[spatial.support == 0.]["mode"]) == set(MODES)
    assert set(spatial[spatial.support > 0.]["mode"]) == {"local-direction", *MODES[1:]}
    assert (spatial.terms >= 1).all()
    assert (spatial[["basis_gap", "log_gap", "basis_excess", "transport_excess"]] <= 1.e-8).all().all()


def test_selection_and_normalized_full_posterior_gains():
    archive, ceilings = verify_history()
    summary = read("probabilities")
    checks = read("checks")
    labels = read("labels")
    assert len(summary) == 6 and not summary.duplicated(["mode", "threshold_km3"]).any()
    assert len(checks) == 3*256 and not checks.duplicated(["mode", "group"]).any()
    assert len(labels) == 2*checks.selected.sum()
    assert set(checks.slug) == set(summary.slug) == {SLUG}
    assert set(checks.input_sha256) == set(summary.input_sha256) == {DIGEST}
    assert set(labels["mode"]) == set(checks["mode"]) == set(summary["mode"]) == set(MODES)
    assert set(labels.threshold_km3) == set(LEVELS)
    assert not labels.duplicated(["mode", "group", "shape", "threshold_km3"]).any()
    assert labels["shape"].between(0, 881).all() and labels.group.between(0, 255).all()
    assert labels[["by_weight", "by_100", "by_10000"]].any(axis=1).all()
    assert (labels.sd_low >= 0.).all() and (labels.sd_high >= labels.sd_low).all()
    assert (labels.log_weight <= 0.).all()
    assert (labels[["updated_log", "previous_log", "expansion_log"]] <= 0.).all().all()
    for mode in MODES:
        groups = checks[checks["mode"] == mode].sort_values("group")
        np.testing.assert_array_equal(groups.group, np.arange(256))
        assert groups.selected.between(16, 48).all()
        assert (groups.certificates >= 0).all() and (groups.certificates <= 8*groups.selected).all()
        earlier = None
        for level in LEVELS:
            row = summary[(summary["mode"] == mode) & (summary.threshold_km3 == level)].iloc[0]
            assert row.components == 225792 and row.selected == groups.selected.sum()
            assert row.gain_error <= 1.e-8 and row.previous_error <= 1.e-8
            ids = ["group", "shape"]
            entries = labels[(labels["mode"] == mode) & (labels.threshold_km3 == level)].sort_values(ids)
            assert len(entries) == row.selected
            sel = entries.groupby("group")[["by_weight", "by_100", "by_10000"]].sum()
            assert sel.shape == (256, 3) and (sel == 16).all().all()
            np.testing.assert_array_equal(entries.groupby("group").size(), groups.selected)
            if earlier is not None:
                compare = ids+["by_weight", "by_100", "by_10000", "log_weight"]
                pd.testing.assert_frame_equal(earlier[compare].reset_index(drop=True),
                                              entries[compare].reset_index(drop=True))
                for col in ("previous_log", "expansion_log", "updated_log"):
                    assert (entries[col].to_numpy() <= earlier[col].to_numpy()+1.e-8).all()
            earlier = entries
            assert fsum(exp(v) for v in entries.log_weight) <= 1.+1.e-12
            assert abs(fsum(exp(v) for v in entries.log_weight)-row.selected_mass) <= 1.e-12
            masses = entries.groupby("group").log_weight.apply(lambda x: fsum(exp(z) for z in x))
            np.testing.assert_allclose(masses, groups.selected_mass, rtol=1.e-12, atol=1.e-15)
            original = []
            improved = []
            standalone = []
            for e in entries.itertuples(index=False):
                b = e.expansion_log_mean-log(level)
                s = e.sd_low if b <= 0. else e.sd_high
                prob = .5*erfc(-b/(s*sqrt(2.))) if s > 0 else float(b > 0.)
                assert abs(prob-exp(e.expansion_log)) < 1.e-11
                expected = max(e.previous_log, e.expansion_log)
                assert e.updated_log == expected
                assert e.winning_rule == (e.expansion_rule if e.expansion_log > e.previous_log else "previous")
                original.append(exp(e.log_weight+e.previous_log))
                improved.append(exp(e.log_weight)*max(0., prob-exp(e.previous_log)))
                standalone.append(exp(e.log_weight)*prob)
            assert row.improved == sum(entries.updated_log > entries.previous_log)
            assert abs(fsum(original)-row.selected_previous) < 1.e-11
            assert abs(fsum(improved)-row.gain) < 1.e-11
            assert abs(fsum(original+improved)-row.selected_updated) < 1.e-11
            assert abs(exp(archive[mode, level])+fsum(improved)-row.updated) < 1.e-11
            # Post hoc, discard every earlier floor and every unselected term.
            # Even this partial numerator under the full posterior suffices
            # for both new strict comparisons with the tapered model.
            if (mode, level) in ((MODES[0], 100), (MODES[1], 10000)):
                claim = .048262 if level == 100 else .00094463
                assert fsum(standalone) > claim > ceilings[MODES[2], level]+1.e-7
            assert row.upper == ceilings[mode, level] or abs(row.upper-ceilings[mode, level]) < 1.e-15
            assert 0. < row.previous <= row.updated <= row.upper <= 1.


def test_every_old_and_revised_strict_comparison():
    panel = read("probabilities").set_index(["mode", "threshold_km3"])
    order = read("ordering").set_index(["threshold_km3", "first", "second"])
    assert len(order) == 6 and order.index.is_unique
    for level in LEVELS:
        for a, b in combinations(MODES, 2):
            row = order.loc[level, a, b]
            l, r = panel.loc[a, level], panel.loc[b, level]
            for name in ("previous", "updated"):
                if l[name] > exp(1.e-8)*r.upper:
                    winner = a
                elif r[name] > exp(1.e-8)*l.upper:
                    winner = b
                else:
                    winner = "unresolved"
                assert row[name+"_larger"] == winner
            np.testing.assert_allclose([row.first_lower_over_second_upper, row.second_lower_over_first_upper],
                                       [l.updated/r.upper, r.updated/l.upper], rtol=1.e-13)


def test_one_times_ten_to_minus_eight_slack_is_unattainable_at_both_levels():
    # Two close binary64 log scores here have equal exponents, and hence
    # differ by an integer number of ulps of log T. Sterbenz subtraction
    # is exact. Equality with the code tolerance would require an integer.
    from fractions import Fraction

    for value in np.log(LEVELS):
        tolerance = np.float64(1.e-8)
        radius = np.spacing(value)
        assert np.spacing(value-tolerance) == radius == np.spacing(value+tolerance)
        assert (Fraction(float(tolerance))/Fraction(float(radius))).denominator > 1


def test_post_hoc_regional_shift_identity_and_two_cell_reversal():
    # Generic linear model, not a survey or a member of the wrapped grid.
    W = np.array([[4., 1.], [4., 2.]])
    X = W[:1]
    K = X @ X.T+.25*np.eye(1)
    C = np.eye(2)-X.T @ np.linalg.solve(K, X)
    np.testing.assert_allclose(69.*C, [[5., -16.], [-16., 65.]], atol=5.e-14)
    variance = np.diag(W @ C @ W.T)
    np.testing.assert_allclose(69.*variance, [17., 84.], atol=1.e-12)
    for y in (-4., 0., 6.):
        b = X.T @ np.linalg.solve(K, [y])
        for delta in (.01, 1., 4.):
            revised = X.T @ np.linalg.solve(K, [y+delta])
            projected = W @ b-delta*(W @ C[:, 0])/4.
            np.testing.assert_allclose(W @ revised-delta, projected, atol=5.e-15)
            evidence = -delta*b[0]/4.-delta**2*(1.-C[0, 0])/32.
            direct = -.5*((y+delta)**2-y**2)/K[0, 0]
            np.testing.assert_allclose(evidence, direct, atol=5.e-15)
            if y == 0.:
                np.testing.assert_allclose(projected, np.array([-1., 3.])*delta/69., atol=5.e-15)
                assert np.exp(projected+variance/2.).sum() > np.exp(variance/2.).sum()


def test_post_hoc_quantile_consequences_across_the_reported_band():
    """Compare strict-tail limits to 1-p on both ends of each probability band."""
    from csv import DictReader
    from decimal import Decimal

    def table(folder, name):
        with (STUDIES/folder/(name+".csv")).open(encoding="utf-8", newline="") as f:
            rows = list(DictReader(f))
        assert {r["input_sha256"] for r in rows} == {DIGEST}
        result = {(r["mode"], Decimal(r["threshold_km3"])): r for r in rows}
        assert len(result) == len(rows)
        return result

    new = table("enco-sector-sums", "probabilities")
    old = table("enco-interpolation", "decisions")
    planet = max(t for _, t in old)
    assert planet > 10**12
    original, normalized, tapered = MODES
    # A looser sensitivity allowance than the log-comparison tolerance.
    guard = Decimal("1e-7")
    lower = {key: Decimal(r["lower"]) for key, r in old.items()}
    lower.update({key: Decimal(r["updated"]) for key, r in new.items()})
    upper = {key: Decimal(r["upper"]) for key, r in old.items()}
    assert lower[original, 100] > Decimal(".05")+guard
    assert upper[tapered, 100] < Decimal(".05")-guard
    # Every percentile from 99.9 through 99.925, including both endpoints.
    assert min(lower[original, planet], lower[normalized, 10000],
               lower[tapered, 100]) > Decimal(".001")+guard
    assert max(upper[normalized, 1000000], upper[tapered, 10000]) < Decimal(".00075")-guard
    # Confirm the original 97.5th-percentile classifications are unchanged.
    for key in new:
        classify = "above" if lower[key] > Decimal(".025")+guard else (
            "at most" if upper[key] < Decimal(".025")-guard else "unresolved")
        assert old[key]["percentile_975"] == classify
