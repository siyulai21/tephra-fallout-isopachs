"""Public checks on attainable residual events and discrete-label dual bounds."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from benchmarks.wrapped_angular.enco_residual import LEVEL, MARGIN, TOL
from benchmarks.wrapped_angular.enco_residual_study import BASE, GROUPS, SHAPES, SLUG, SURVEYS, read_table


TOP = Path(__file__).resolve().parents[1]
DIR = BASE.with_name("enco-residual")
SCOPE = ["slug", "subdivisions"]
KEY = SCOPE+["direction", "threshold_km3"]


def table(name, folder=DIR):
    return read_table(folder/(name+".csv"))


def test_records_and_variance_identity_with_complete_readings():
    inventory = table("sources")
    assert not inventory.path.duplicated().any()
    assert inventory.sha256.str.fullmatch("[0-9a-f]{64}").all()
    older = table("sources", BASE)
    pd.testing.assert_frame_equal(older, inventory.iloc[:len(older)])
    for path, digest in inventory.itertuples(index=False):
        relative = Path(path)
        assert not relative.is_absolute() and ".." not in relative.parts
        # The publication ledger preserves historical code identities.
        # Reproduction checks them on import. Future code can evolve.
        if relative.suffix != ".py":
            assert sha256((TOP/relative).read_bytes()).hexdigest() == digest
    surveys = table("surveys").set_index("slug")
    earlier = table("surveys", BASE).set_index("slug")
    assert set(surveys.index) == set(SURVEYS)
    for field in ("checkpoint", "posterior_sha256", "input_sha256", "earth_integrals_sha256"):
        pd.testing.assert_series_equal(surveys[field], earlier[field])
    assert (surveys.groups == GROUPS).all() and (surveys.labels == SHAPES*GROUPS).all()
    for field in ("block_sha256", "log_mass_sha256", "upper_shift_sha256", "lower_shift_sha256"):
        assert surveys[field].str.fullmatch("[0-9a-f]{64}").all()
        assert surveys[field].nunique() == len(SURVEYS)
    rows = table("groups")
    assert len(rows) == GROUPS*len(SURVEYS) and set(rows.slug) == set(SURVEYS)
    for slug, part in rows.groupby("slug"):
        np.testing.assert_array_equal(part.group, np.arange(GROUPS))
        assert (part.labels == SHAPES).all()
        assert (part.remaining > 0.).all() and (part.remaining <= part.point_variance).all()
        assert (part.remaining >= part.lower_limit-TOL).all()
        np.testing.assert_allclose(part.point_variance-part.removed, part.remaining, atol=1.e-14, rtol=0.)
        np.testing.assert_allclose(part.direct, part.remaining, atol=TOL, rtol=0.)
        assert (part.shift_min == 0.).all() and (part.shift_max > 0.).all()
        assert part.max_loss.min() >= 0. and part.shift_error.max() <= TOL
        assert part[["point_error", "shifted_point_error"]].max().max() <= 1.e-7
        if slug == SLUG:
            assert part.equal.sum() == GROUPS*SHAPES
            assert surveys.loc[slug, "upper_shift_sha256"] == surveys.loc[slug, "lower_shift_sha256"]


def test_variation_and_evidence_at_every_subdivision():
    left, right = (table("variation", path).set_index(SCOPE) for path in (DIR, BASE))
    assert len(left) == 5 and left.index.is_unique and left.index.equals(right.index)
    assert (left.evidence_error <= 1.e-7).all()
    evidence = [k for k in left if "log_" in k]
    assert len(evidence) == 11
    np.testing.assert_allclose(left[evidence], right[evidence], atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(left.state_lower, left[["forward", "reverse", "prior_label_floor"]].max(axis=1))
    np.testing.assert_array_equal(left.label_upper, right.label_high)
    np.testing.assert_array_equal(left.state_upper, right.state_high)
    np.testing.assert_array_equal(left.exceeds_labels, left.state_lower-left.label_upper > TOL)
    assert (left.state_lower <= left.state_upper+TOL).all()
    assert abs(left.loc[(SLUG, 0), "state_lower"]-left.loc[(SLUG, 0), "state_upper"]) <= TOL


def test_rebuild_mixed_costs_powers_and_discrete_dual():
    old, decisions = [table(name, folder).set_index(KEY) for name, folder in
                      (("transfers", BASE), ("decisions", DIR))]
    assert len(decisions) == 20 and decisions.index.is_unique and decisions.index.equals(old.index)
    for key, name in (("limit", "limit"), ("state_upper", "best"), ("prior_volume_floor", "old_target_lower")):
        np.testing.assert_array_equal(decisions[key], old[name])
    sizes = {k: g.set_index("proposal") for k, g in table("sizes").groupby(KEY)}
    prices = {k: g.set_index("proposal") for k, g in table("prices").groupby(KEY)}
    assert set(sizes) == set(decisions.index)
    for key, row in decisions.iterrows():
        candidates = sizes[key]
        assert candidates.index.is_unique and {"zero", "one", "left", "right"} <= set(candidates.index)
        assert candidates.error.max() <= TOL
        assert candidates.loc["right", "log_lambda"]-candidates.loc["left", "log_lambda"] == 64./2**28
        take = candidates.loc[[row.feasible, row.other]]
        logweights = [row.log_feasible_weight, row.log_other_weight]
        assert abs(logsumexp(logweights)) <= 1.e-12
        cost, power = [np.exp(logsumexp(take[name]+logweights)) for name in ("log_source", "log_target")]
        assert abs(cost-row.source) < 1.e-12 and row.source <= row.limit
        assert abs(power-row.mixed_power) < 1.e-12
        assert abs(row.adjusted-row.limit*(1.-MARGIN)) < 1.e-12
        assert abs(row.attainable-min(power, row.threshold_control, 1.)) < 1.e-12
        assert row.check_min_slack >= -TOL and row.attainable <= row.state_upper+TOL
        if key[0] == SLUG:
            assert row.state_upper-row.attainable <= TOL
        if row.limit in (0., 1.):
            assert key not in prices and row.limit == row.label_upper
        else:
            offers = prices[key]
            assert set(offers.index) == {"unit", "left", "right"}
            objective = np.exp(offers.log_lambda)*row.limit+offers.excess
            np.testing.assert_allclose(objective, offers.objective, atol=1.e-13, rtol=1.e-15)
            assert abs(row.label_upper-min(row.label_additive, objective.min())) < 1.e-12
        assert row.exceeds_labels == (row.attainable-row.label_upper > TOL)
        expected = ("insufficient" if row.attainable > LEVEL+TOL else
                    "sufficient" if row.state_upper < LEVEL-TOL else "unresolved")
        assert row.source_alone == expected


def test_saved_synthetic_controls_include_a_specific_counterexample():
    cdf = table("conditional")
    assert len(cdf) == 32 and cdf.error.max() < 1.e-10
    examples = table("controls").set_index("example")
    assert len(examples) == 7 and examples.index.is_unique
    assert examples.loc["shift", "y_event"] < LEVEL < examples.loc["shift", "x_event"]
    assert (examples.source <= examples.limit).all()
    assert (examples.label_upper-examples.label_exact).abs().max() <= TOL
    assert len(table("control_prices")) == 15
    witness = table("control_sizes")
    assert witness.ties.sum() > 0 and witness.tiny_source.sum() > 0
