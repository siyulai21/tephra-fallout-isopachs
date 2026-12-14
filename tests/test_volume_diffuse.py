"""Controls for the two-shape experiment, independent of the realized calibration trials."""

from hashlib import sha256
import csv
import json
from math import log, sqrt

import numpy as np
import pytest
from scipy.special import logsumexp, ndtr
from scipy.stats import multivariate_normal

from benchmarks.wrapped_angular.volume_diffuse import Rule, Survey, change, oracle, rules
from benchmarks.wrapped_angular.volume_diffuse_calc import HERE, risks, volume_pair
from benchmarks.wrapped_angular.volume_diffuse_direct import direct, repeated
from benchmarks.wrapped_angular.volume_diffuse_profiles import Reports, log_parts, posterior
from benchmarks.wrapped_angular import volume_diffuse_study as study


def models(v=(2.0, 2.75)):
    return tuple(r for r in rules(v) if r.shift == "reference" and r.model in ("shared", "independent"))


def test_constant_offset_and_zero_contrast():
    # Same normalized shapes. The volume priors give exactly equal likelihood.
    shared, indep = models()
    for truth in (0, 1):
        survey = Survey(np.repeat(0.75, 7), truth)
        tied = survey.evaluate(indep, 32)
        assert tied == pytest.approx({"choose_1": 0.5, "error": 0.5, "expected_log_odds": 0.0})
        a, b = survey.paired(shared, indep, 32)
        assert a + b == pytest.approx(0.5)
        assert a - b == pytest.approx(0.5 - survey.evaluate(shared, 32)["choose_1"])
        assert survey.paired(indep, shared, 32) == pytest.approx([b, a])
        assert survey.paired(indep, indep, 32) == (0.0, 0.0)
        nothing = Survey(np.zeros(4), truth)
        assert nothing.evaluate(shared, 32) == pytest.approx(tied)
        assert oracle(np.zeros(4), truth) == pytest.approx(tied)
        assert nothing.paired(*models((2.0, 2.0)), 32) == (0.0, 0.0)
    with pytest.raises(ValueError, match="same first"):
        survey.paired(shared, Rule("independent", "small", indep.anchors), 16)


def test_same_profile_after_removing_constant():
    points = np.array([-5.0, 2.0, 0.0, -1.0, 3.0, 4.0, -0.875, 0.125])
    reports = Reports.from_profile(points, (-1.0, 3.0))
    assert reports.counts() == dict(points=6, upper=1, lower=1)
    _, rule = models()
    scores = np.stack([log_parts(reports, points + d, 2.0 + d, rule, j) for j, d in enumerate((0.0, 0.75))])
    np.testing.assert_allclose(scores[0], scores[1], rtol=0.0, atol=1.0e-11)
    assert posterior(scores)["probability_1"] == pytest.approx(0.5)


def test_switch_tail_and_direction():
    p = change(8.5, 9.0)
    assert p > 0 and p == pytest.approx(ndtr(-8.5) - ndtr(-9), rel=1.0e-10, abs=1.0e-30)
    assert change(9.0, 8.5) == 0 and change(-9.0, -8.5) == pytest.approx(p, rel=1.0e-10, abs=1.0e-30)
    a = Reports.from_profile([-2.0], (-1.0, np.inf))
    b = Reports.from_profile([0.0], (-np.inf, -1.0))
    ruleset = list(rules((2.0, 2.0)))
    for rule in [ruleset[0], *models()]:

        def evidence(r, m):
            return np.exp(logsumexp(log_parts(r, np.array([m]), 2.0, rule, 0)))

        assert evidence(a, -1.5) > evidence(a, -0.5)
        assert evidence(b, -1.5) < evidence(b, -0.5)
        assert evidence(a, -0.75) + evidence(b, -0.75) == pytest.approx(1.0, abs=1.0e-10, rel=0)
        if rule.anchors is not None:
            assert evidence(a, -0.75) == pytest.approx(
                ndtr((-1.0 + 0.75 + 2.0 - rule.centres) / sqrt(16.0 + 0.4**2)).mean()
            )


@pytest.mark.parametrize("cut", [-20.0, 4.0, 26.0])
def test_only_limits_remote_tail_and_reversed_labels(cut):
    reports = Reports.from_profile([-9.0, 9.0, -6.0, 7.0], (-2.0, 2.0))
    assert reports.counts() == dict(points=0, lower=2, upper=2)
    fields = np.array([[-2.0, 1.0, 0.0, 3.0], [-2.0, 2.0, 0.0, 2.0]])
    volumes = np.array([2.0, 2.75])
    for rule in models():

        def logs(f, r, w=volumes, x=fields):
            return np.array([f(reports, x[j], w[j], r, j, cut=cut) for j in (0, 1)])

        parts = logs(log_parts, rule)
        assert np.isfinite(parts).all()
        if cut != 4.0:
            assert parts.min() < -750.0
        np.testing.assert_allclose(parts, logs(direct, rule), rtol=0.0, atol=1.0e-6)
        old, rev = posterior(parts), posterior(logs(log_parts, rule.reverse(), volumes[::-1], fields[::-1]))
        assert old["log_odds"] == pytest.approx(-rev["log_odds"])
        for key in ("log_above", "log_below_or_equal"):
            assert old[key] == pytest.approx(rev[key])
        if rule.model == "independent":
            u = np.array([0.8125, -1.125])
            shifted = Rule(rule.model, rule.shift, tuple(volumes + u))
            np.testing.assert_allclose(
                parts, logs(log_parts, shifted, volumes + u, fields + u[:, None]), rtol=0.0, atol=1.0e-8
            )


def test_all_exact_full_gaussian_and_risks():
    y = np.array([-0.2, 0.5, 0.15, 3.1, 3.76])
    reports = Reports.from_profile(y, (-10.0, 10.0))
    fields = np.vstack((y, y + np.array([0.12, -0.25, 0.30, -0.1, 0.3])))
    v = np.array([2.0, 2.75])
    a, b = models()
    for rule in (a, b):
        for j in range(2):
            m = rule.centres - rule.anchors[j]
            mat = 0.16 * np.eye(len(y)) + 16.0
            ref = multivariate_normal.logpdf(y - fields[j] - m[:, None], cov=mat)
            parts = log_parts(reports, fields[j], v[j], rule, j)
            assert logsumexp(parts) == pytest.approx(logsumexp(ref) - log(len(m)), abs=1.0e-10)
            np.testing.assert_allclose(
                parts, direct(reports, fields[j], v[j], rule, j), rtol=0.0, atol=1.0e-8
            )
    for truth in (0, 1):
        survey = Survey(fields[1] - fields[0], truth)
        left, right = (survey.evaluate(r, 32) for r in (a, b))
        ref = repeated(fields, truth, a, b)
        np.testing.assert_allclose(
            [
                left["expected_log_odds"],
                right["expected_log_odds"],
                left["choose_1"],
                right["choose_1"],
                *survey.paired(a, b, 32),
            ],
            ref,
            rtol=0.0,
            atol=1.0e-8,
        )
    with pytest.raises(ValueError, match="Incomplete"):
        list(risks([]))
    with pytest.raises(ValueError, match="Duplicate truth"):
        list(risks([dict(model="oracle", prior="none", truth=0, error=0.5)] * 2))


def readtable(name):
    with (HERE / (name + ".csv")).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_ledger_and_risk_signs():
    study.inputs()
    meta = json.loads((HERE / "receipt.json").read_bytes())
    assert meta["jobs"] == list(study.JOBS)
    assert meta["identity"] == study.identity()
    assert meta["rows"] == dict(checks=36, paired=216, profiles=1728, repeated=576, risks=288)
    tables = {}
    for name in study.TABLES:
        raw = (HERE / (name + ".csv")).read_bytes()
        assert sha256(raw).hexdigest() == meta["sha256"][name + ".csv"]
        tables[name] = readtable(name)
        assert len(tables[name]) == meta["rows"][name]
    assert np.exp(volume_pair(2.0)) == pytest.approx([50.0, 121.31], abs=0.005)
    for scale, seed in study.JOBS.values():
        data = {}
        for name, rows in tables.items():
            data[name] = [
                {
                    **r,
                    **{
                        k: int(r[k])
                        for k in ("sites", "truth", "scale_km", "layout", "upper", "points", "lower")
                        if k in r
                    },
                }
                for r in rows
                if int(r["scale_km"]) == scale and int(r["layout"]) == seed
            ]
        study.roster(data, scale, seed)
        for mask in study.MASKS:
            chosen = [r for r in data["repeated"] if r["mask"] == mask]
            results = {(r["model"], r["prior"], r["truth"]): float(r["error"]) for r in chosen}
            for r in data["paired"]:
                if r["mask"] != mask:
                    continue
                t = r["truth"]
                s, i = [results[(m, r["prior"], t)] for m in ("shared", "independent")]
                assert s == pytest.approx(float(r["shared_error"]))
                assert i == pytest.approx(float(r["independent_error"]))
                assert i - s == pytest.approx(float(r["independent_minus_shared"]), abs=1.0e-12)
                forward, backward = float(r["switch_0_to_1"]), float(r["switch_1_to_0"])
                assert min(forward, backward) >= 0
                assert forward + backward == pytest.approx(float(r["disagree"]))
                assert (1 - 2 * t) * (forward - backward) == pytest.approx(i - s, abs=1.0e-12)
                if scale == 2500 and mask in {"truncated", "uncensored"}:
                    assert (1 if t else -1) * (i - s) * (-1 if r["prior"] == "large" else 1) > 1.0e-7
            for r in data["risks"]:
                if r["mask"] != mask:
                    continue
                q = [results[(r["model"], r["prior"], t)] for t in (0, 1)]
                oracle_error = results[("oracle", "none", 0)]
                assert sum(q) / 2 >= oracle_error - 1.0e-12
                assert float(r["mean_error"]) == pytest.approx(sum(q) / 2)
                assert float(r["worst_error"]) == pytest.approx(max(q))
        copied = {**data, "paired": data["paired"][:-1]}
        with pytest.raises(ValueError, match="Incomplete"):
            study.roster(copied, scale, seed)


def test_new_checkpoint_only_and_damage(tmp_path):
    path = tmp_path / "job.json"
    study.atomic_new(path, b'{"sha256":"incorrect"}')
    with pytest.raises(FileExistsError):
        study.atomic_new(path, b"replacement")
    with pytest.raises(ValueError, match="damaged"):
        study.job(path, next(iter(study.JOBS)))
    assert path.read_bytes() == b'{"sha256":"incorrect"}'
    with pytest.raises(ValueError, match="Changed result"):
        study.compare(b"mask,probability\nsector,0.9\n", b"mask,probability\nrandom,0.9\n")
    with pytest.raises(ArithmeticError, match="Deviation"):
        study.compare(b"p\n.80\n", b"p\n.81\n")
