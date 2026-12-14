"""Independent checks on the delivered two-survey probability limits."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, logsumexp

from benchmarks.wrapped_angular.enco_moment_data import DISK, GROUPS, SHAPES, SLUG, STUDIES
from benchmarks.wrapped_angular.enco_overlap import LOG_TOL, TOL
from benchmarks.wrapped_angular.enco_residual_study import read_table


TOP = Path(__file__).resolve().parents[1]
BASE = STUDIES/"enco-moment-transfer"
KEYS = ["slug", "subdivisions", "adverse", "threshold_km3"]


def table(name, base=BASE):
    return read_table(base/(name+".csv"))


def test_inputs_and_complete_covariance_counts():
    inventory = table("sources")
    previous = table("sources", STUDIES/"enco-residual")
    pd.testing.assert_frame_equal(inventory.iloc[:len(previous)], previous)
    assert len(inventory) == len(set(inventory.path)) == 53
    for name, digest in inventory.itertuples(index=False):
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        if not name.endswith(".py"):
            assert sha256((TOP/name).read_bytes()).hexdigest() == digest
    earlier = table("surveys", STUDIES/"enco-residual").set_index("slug")
    records = table("surveys").set_index("slug")
    assert set(records.index) == set(DISK)
    for key in ("checkpoint", "log_mass_sha256", "upper_shift_sha256", "input_sha256", "posterior_sha256"):
        assert records[key].equals(earlier.loc[list(records.index), key])
    g = table("groups")
    for slug in DISK:
        local = g[g.slug == slug]
        assert local.group.tolist() == list(range(GROUPS)) and local.labels.sum() == GROUPS*SHAPES
        assert sha256(local.sigma.to_numpy(dtype="<f8").tobytes()).hexdigest() == records.loc[slug].sigma_sha256
    np.testing.assert_allclose(g.observation, g.coefficient, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(g.sigma**2, np.minimum(g.observation, g.coefficient), atol=1.e-14)
    assert (g.log_variance_lower <= g.observation+1.e-12).all()
    assert (g.log_variance_upper >= g.observation-1.e-12).all()
    assert g.point_error.max() < LOG_TOL and g.shift_error.max() < TOL
    for x, sign in ((g.y_left, 1), (g.y_right, -1)):
        score = -.5*x*x-.5*np.log(2.*np.pi)-log_ndtr(x)-np.log(g.sigma)
        assert (sign*score > 0.).all()


def test_means_and_prior_budgets():
    records = table("means")
    assert len(records) == 6 and not records.duplicated(KEYS[:3]).any()
    groups = table("groups", STUDIES/"enco-overlap")
    evidence = table("means", STUDIES/"enco-overlap").set_index(KEYS[:2])
    for x in records.itertuples():
        old = evidence.loc[x.slug, x.subdivisions]
        v = groups[groups.slug == x.slug]
        bump = LOG_TOL*x.adverse
        first = logsumexp(v.q_log_mean_numerator_upper)+bump
        second = logsumexp(v["q_log_"+("lower"+str(x.subdivisions) if x.subdivisions else "point")])-bump
        assert abs(x.log_numerator-first) < 1.e-11 and abs(x.log_denominator-second) < 1.e-11
        assert abs(np.log(x.upper_km3/old.q_upper_km3)-2.*bump) < 1.e-11
    d = table("decisions")
    old = table("transfers", STUDIES/"enco-overlap")
    for record in d.itertuples():
        row = old[(old.slug == record.slug) & (old.subdivisions == record.subdivisions)
                  & (old.threshold_km3 == record.threshold_km3)].iloc[0]
        p, q = (row.best, row.limit) if row.direction == "q_to_p" else (row.limit, row.best)
        eps = TOL*record.adverse
        assert abs(record.p_previous-p-eps) < 1.e-14 and abs(record.q_previous-q-eps) < 1.e-14


def test_prices_and_adverse_decisions():
    d = table("decisions")
    methods = table("methods")
    prices = table("prices")
    assert (len(d), len(methods), len(prices)) == (24, 72, 288)
    assert (prices.fallback.fillna(0.) == 0.).all()
    np.testing.assert_array_equal(prices.objective, prices.unrefined)
    assert max(prices.error.max(), methods.q_error.max()) < 1.e-11
    assert np.all(d.cap_equal == d.cap_rounded_unit)
    assert np.all(methods.p_upper <= methods.p_direct)
    for key, subset in prices.groupby([*KEYS, "method"], sort=False):
        m = methods.set_index([*KEYS, "method"]).loc[key]
        assert set(subset.proposal) == {"zero", "unit", "left", "right"}
        assert m.p_upper == subset.objective.min()
        for trial in subset.itertuples():
            cost = np.exp(trial.log_lambda)*m.r
            upper = max(trial.raw+trial.reserve, trial.alternate)+cost
            if trial.proposal == "zero":
                upper = min(1., upper)
            assert abs(upper-trial.objective) <= 1.e-13*max(1., upper)
    decision = d.set_index(KEYS)
    for key, x in methods.groupby(KEYS, sort=False):
        row = decision.loc[key]
        eps = TOL if key[2] else 0.
        for proposal in x.itertuples():
            assert proposal.r == min(proposal.q_direct, row.q_previous, row.global_markov)
        assert row.p_upper == min(row.p_previous, x.p_decision.min())
        assert row.q_upper == min(row.q_previous, x.q_decision.min(), row.global_markov+eps)
        for side in ("p", "q"):
            low, high = row[side+"_floor"], row[side+"_upper"]
            assert 0. <= low <= high <= 1.
            assert row[side+"_975"] == ("at most" if high < .025 else "above" if low > .025 else "unresolved")
    enco = d[(d.slug == SLUG) & (d.threshold_km3 == 10000)]
    assert set(enco.p_975) == {"unresolved"} and set(enco.q_975) == {"at most"}
    assert (enco.p_upper < .035941).all() and (enco.p_floor > .01991).all()
    h = d[(d.slug != SLUG) & (d.threshold_km3 == 1.e6) & (d.subdivisions == 256)]
    assert len(h) == 2 and h.p_upper.max() < 1.588e-5 and h.q_upper.max() < 1.113e-5


def test_controls_keep_the_initial_failed_tiny_shift_and_refinement():
    joins, tests, fields = (table(k) for k in ("joins", "budgets", "fields"))
    assert (len(joins), len(tests), len(fields)) == (72, 9, 4)
    assert max(joins.error.max(), tests.error.max(), fields.error.max()) < TOL
    probe = tests[tests.example == "tiny_shift"].iloc[0]
    assert probe.p_unrefined-probe.expected > TOL
    assert abs(probe.p_upper-probe.expected) < 1.e-12
    assert np.all(fields.p <= fields.p_upper) and np.all(fields.q <= fields.q_direct)
    assert (fields.gaussian <= fields.markov).all()
