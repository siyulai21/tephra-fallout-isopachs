"""Cross-check the released all-label probability transfers from grouped totals."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from benchmarks.wrapped_angular.enco_overlap_data import SURVEYS, SLUG, STUDIES, GROUPS, SHAPES, DISK
from benchmarks.wrapped_angular.enco_overlap_study import LEVELS, frozen


FOLDER = STUDIES/"enco-overlap"
INDEX = ["slug", "subdivisions"]
CASES = [(s, k) for s in SURVEYS for k in ((0,) if s == SLUG else (64, 256))]


def read(name):
    return pd.read_csv(FOLDER/f"{name}.csv")


def close(x, y, tolerance=2.e-11):
    np.testing.assert_allclose(x, y, atol=tolerance, rtol=0., equal_nan=False)


def test_registered_groups_and_survey_identities():
    visits = read("surveys").set_index("slug")
    g = read("groups")
    old = pd.read_csv(STUDIES/"enco-huilo/checks.csv").set_index("slug")
    assert visits.index.tolist() == list(SURVEYS)
    assert len(g) == len(SURVEYS)*GROUPS
    assert len(set(visits.implementation)) == 1
    assert len(set(visits.checkpoint)) == len(SURVEYS)
    for slug, (digest, packet, n, intervals, minimum) in SURVEYS.items():
        row = visits.loc[slug]
        assert (row.input_sha256, row.posterior_sha256, row["rows"], row.intervals, row.minima) == (
            digest, packet, n, intervals, minimum)
        if slug != SLUG:
            assert row.assignment_sha256 == old.loc[slug, "assignment_hash"]
        b = g[g.slug == slug]
        assert b.group.tolist() == list(range(GROUPS))
        assert b.slots.sum() == row.slots and row.components == GROUPS*SHAPES
        assert (b.min_eigen > 0.).all() and (b.max_eigen < 1.+1.e-11).all()
        assert b.shift_min.min() == 0. and b.shift_max.max() > 0.
        for key in ("transport_error", "covariance_error", "coefficient_error", "event_mean_error",
                    "stored_covariance_error", "stored_mean_error", "stored_event_violation"):
            assert b[key].between(0., 1.e-8).all()
        for key in ("evidence_error", "p_point_error", "q_point_error"):
            assert b[key].between(0., 1.e-7).all()
        for tag in ("p", "q"):
            assert (b[f"{tag}_reference_excess"] <= 1.e-7).all()
            assert (b[f"{tag}_reference_shortfall"] <= 1.e-7).all()
            cols = [f"{tag}_log_{x}" for x in ("lower64", "lower256", "order128", "upper256", "upper64", "point")]
            assert (np.diff(b[cols].to_numpy(), axis=1) >= -1.e-7).all()


def test_evidence_intervals_and_tv_on_coarser_labels():
    g = read("groups")
    old = read("variation").set_index(INDEX)
    assert old.index.tolist() == CASES
    for slug, n in CASES:
        b = g[g.slug == slug]
        r = old.loc[slug, n]
        masses, logs = [], []
        for tag in ("p", "q"):
            cols = [f"{tag}_log_"+x for x in (f"lower{n or 256}", "order128", f"upper{n or 256}")]
            t = b[cols].to_numpy()
            s = logsumexp(t, axis=0)
            p = logsumexp(b[f"{tag}_log_point"])
            close(p, r[f"{tag}_log_point_weight"])
            close(s-p, r[[f"{tag}_log_event_{x}" for x in ("low", "order128", "high")]].to_numpy())
            masses.append(np.exp(t-s[::-1]))
            logs.append(s)
        close(logs[1]-logs[0][::-1], [r.log_ratio_low, r.log_ratio_order128, r.log_ratio_high])
        for x, y in (masses, masses[::-1]):
            # Coarsen the labelled state to 256 groups. The positive-part
            # inequality still supplies a lower bound at this resolution.
            floor = np.maximum(0., x[:, 0]-y[:, 2]).sum()
            assert floor <= r.label_low+1.e-10
        assert 0. <= r.label_low <= r.state_low+1.e-10
        assert r.label_low <= r.label_high+1.e-10
        assert r.state_low <= min(r.state_high, r.affinity_tv_upper)+1.e-10
        assert r.historical_error < 1.e-8 and r.arithmetic_width < 1.e-8
        if n == 0:
            close(r.forward, r.reverse)
            close(r.state_high, r.state_low)
        else:
            close(r.state_high, min(1., r.forward, r.reverse))
    check = read("derivatives")
    a = old.loc[SLUG, 0]
    assert check.steps.tolist() == [32, 128]
    assert check.lower.iloc[0] < check.lower.iloc[1] < a.state_low
    assert check.upper.iloc[0] > check.upper.iloc[1] > a.state_high


def test_dual_objectives_and_decisions():
    rows, proposals = read("transfers"), read("multipliers")
    assert len(rows) == len(CASES)*len(LEVELS) and len(proposals) == 3*len(rows)
    decisions = read("variation").set_index(INDEX)
    index = [*INDEX, "threshold_km3"]
    rows = rows.set_index(index)
    expected = {(*case, t) for case, t in product(CASES, LEVELS)}
    assert rows.index.is_unique and set(rows.index) == expected
    assert set(proposals.set_index(index).index) == expected
    for (slug, n, t), group in proposals.groupby(index):
        r = rows.loc[slug, n, t]
        a, b = frozen(slug)
        k = LEVELS.index(t)
        close([r.limit, r.old_target_lower], [a[k], b[k]])
        assert r.direction == ("q_to_p" if slug == SLUG else "p_to_q")
        assert group.proposal.tolist() == ["unit", "left", "right"]
        assert group.direction.eq(r.direction).all()
        assert group.arithmetic_width.max() < 1.e-8
        unit, left, right = group.log_lambda
        assert unit == 0. and -32. <= left < right <= 32.
        close(right-left, 2.**-22)
        values = np.exp(group.log_lambda)*r.limit+group.excess
        close(values, group.objective)
        tv = decisions.loc[slug, n].state_high
        close(r.additive, min(1., r.limit+tv))
        close(r.best, min(r.additive, values.min()))
        close(r.volume_tv_lower, max(0., b[k]-a[k]))
        assert r.volume_tv_lower <= tv+1.e-8
        assert 0. <= r.old_target_lower <= r.best+1.e-8
        label = "above" if r.old_target_lower > .025 else "at most" if r.best < .025 else "unresolved"
        assert label == r.percentile_975


def test_moments_resolve_full_denominator_and_no_screen():
    g = read("groups")
    h = read("means").set_index(INDEX)
    assert h.index.tolist() == [c for c in CASES if c[0] in DISK]
    for (slug, n), row in h.iterrows():
        part = g[g.slug == slug]
        numerator = logsumexp(part.q_log_mean_numerator_upper)
        denominator = logsumexp(part[f"q_log_lower{n or 256}"])
        close([numerator, denominator], [row.q_log_numerator_upper, row.q_log_evidence_low])
        close(numerator-denominator, np.log(row.q_upper_km3))
        if n == 0:
            close(np.log(row.old_q_upper_km3), np.log(row.q_upper_km3), 1.e-8)
        else:
            assert row.old_p_lower_km3 > 26121.


def test_alternate_arithmetic_includes_every_label():
    records = read("arithmetic").set_index(INDEX)
    assert records.index.tolist() == CASES
    assert records.components.eq(GROUPS*SHAPES).all()
    assert records.checks.between(17, 29).all()
    assert records.maximum_error.between(0., 1.e-8).all()
    for key in ("underflow_p", "underflow_q"):
        assert records[key].between(0, GROUPS*SHAPES-1).all()


def test_absolute_ceiling_sensitivity_propagates_through_multipliers():
    """Rebuild the post hoc stress comparison from both price ledgers."""
    keys = INDEX+["direction", "threshold_km3"]
    old = read("transfers").set_index(keys)
    new = read("sensitivity").set_index(keys)
    assert old.index.equals(new.index) and old.index.is_unique
    original = {k: p for k, p in read("multipliers").groupby(keys)}
    fresh = {k: p for k, p in read("stress_prices").groupby(keys)}
    assert len(fresh) == 4
    previous = None
    for key, item in old.iterrows():
        result = new.loc[key]
        x = item.limit+1.e-8
        close(result.source, x)
        close(result.floor, max(0., item.old_target_lower-1.e-8))
        terms = original[key]
        enlarged = np.exp(terms.log_lambda)*x+terms.excess+1.e-8
        fixed = min(1., item.additive+2.e-8, enlarged.min())
        close(result.fixed, fixed)
        upper = fixed
        if key[0] == SLUG:
            checked = fresh[key]
            assert len(checked) == 3 and checked.direct_error.max() < 1.e-8
            values = np.exp(checked.log_lambda)*x+checked.excess
            close(values, checked.objective)
            upper = min(fixed, values.min()+1.e-8)
            if previous is not None:
                close(previous-upper, result.adjacent_gap)
            previous = result.floor
        close(upper, result.upper)
        assert result.upper >= item.best-1.e-12
        conclusion = "above" if result.floor > .025 else "at most" if upper < .025 else "unresolved"
        assert conclusion == result.percentile_975
        assert result.changed == (item.percentile_975 != conclusion)
