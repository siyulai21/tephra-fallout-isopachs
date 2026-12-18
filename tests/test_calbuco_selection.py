"""Analytical and enumeration controls for the conditional Calbuco study."""

import csv
from hashlib import sha256
from itertools import combinations, product
import json

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.integrate import quad
from scipy.stats import qmc

from benchmarks.wrapped_angular import calbuco_selection as study


def test_independent_normal_tree_and_conditioning():
    rng = np.random.default_rng(47)
    mu = np.array([[.2, -.4, .6, -.8], [-.3, 1., .1, .9]])
    w = np.array([.7, .3])
    q, joint = study.integrate(mu, np.eye(4), w, rng.random((2, 2)))
    for a, b in product((0, 1), repeat=2):
        i = a + 2 * b
        p = ndtr(mu[:, 2:] * [2 * a - 1, 2 * b - 1]).prod(axis=1)
        assert q[i] == pytest.approx(w @ p, rel=1e-13)
        np.testing.assert_allclose(joint[i], (w * p) @ ndtr(mu[:, :2]), atol=1e-14)
    assert q.sum() == pytest.approx(1.)


@pytest.mark.parametrize("r", [-.7, .7])
def test_four_patterns_against_bivariate_and_trivariate_normal_identities(r):
    # S_i = 0.8 Y_i + 0.6 independent standard noise. All thresholds are zero.
    y = np.array([[1., r], [r, 1.]])
    cov = np.block([[.64 * y + .36 * np.eye(2), .8 * y], [.8 * y, y]])
    u = qmc.Sobol(2, scramble=True, seed=947).random_base2(14)
    q, joint = study.integrate(np.zeros((len(u), 4)), cov, np.full(len(u), 1 / len(u)), u)
    for a, b in product((-1, 1), repeat=2):
        i = int(a > 0) + 2 * int(b > 0)
        pair = np.arcsin(a * b * r)
        expected = .25 + pair / (2 * np.pi)
        assert q[i] == pytest.approx(expected, abs=3e-5)
        for k in (0, 1):
            terms = pair + np.arcsin(a * cov[k, 2]) + np.arcsin(b * cov[k, 3])
            assert joint[i, k] == pytest.approx(.125 + terms / (4 * np.pi), abs=3e-5)
    np.testing.assert_allclose(joint.sum(axis=0), .5, atol=3e-5)


def test_update_can_change_a_call():
    # S ~ N(-1, 1), Y = S + independent N(0, 1). Integrate over S independently.
    mu = np.tile([-1., -1.], (8192, 1))
    u = (np.arange(len(mu))[:, None] + .5) / len(mu)
    q, joint = study.integrate(mu, np.array([[1., 1.], [1., 2.]]), np.full(len(mu), 1 / len(mu)), u)
    exact = quad(lambda s: np.exp(-.5 * (s+1)**2) * ndtr(s) / np.sqrt(2 * np.pi), 0, np.inf)[0]
    assert q[1] == pytest.approx(ndtr(-1 / np.sqrt(2)), abs=1e-12)
    assert joint[1, 0] == pytest.approx(exact, abs=2e-8)
    assert ndtr(-1) < .25 < joint[1, 0] / q[1]
    with pytest.raises(ValueError, match="open interval"):
        study.integrate(mu[:1], np.eye(2), np.ones(1), np.zeros((1, 1)))


def test_selector_by_hand_and_strict_boundary():
    # Uniform sign patterns. A single boundary changes the named set and the union.
    q = np.full(256, 1 / 256)
    bg = np.where(study.signs(8)[15], .1, .9)
    joint = np.tile(bg, (256, 1)) * q[:, None]
    # Break just one tail classification, at equality with the prespecified cut.
    joint[13, 0] = q[13] * .25
    scores, masks = study.score(q, joint, bg)
    assert masks["frozen"][13, 0] and not masks["refit"][13, 0]
    np.testing.assert_allclose(scores["frozen_all"], [2/256, 9/256, 4.5])
    np.testing.assert_allclose(scores["refit_all"], [1/256, 8/256, 8.])
    np.testing.assert_allclose(scores["refit_four"], [1/70, 1/70, 1.])


def test_signed_tilts_equal_separately_reflected_orthants():
    cov = np.array([[.8, .4], [.4, 1.]])
    mu = np.array([[.2, .9], [-.7, 1.], [.3, .7], [-1., -1.5]])
    directions = np.array(list(product((-1, 1), repeat=2)))
    t, cap = study.screen.tilt(mu, cov, directions)
    for i, sign in enumerate(directions):
        a, b = study.screen.tilt(mu[[i]] * sign, cov * np.outer(sign, sign))
        np.testing.assert_allclose(t[i] * sign, a[0], atol=1e-14)
        assert cap[i] == pytest.approx(b[0], abs=1e-14)


@pytest.mark.parametrize("case,d,n_tail", [("signed", 8, 9), ("extra", 10, 176)])
def test_saved_survey_and_tail_arithmetic(case, d, n_tail, tmp_path, calbuco_metadata_engine):
    data, keep, take = study.split(case)
    record = json.loads((study.FOLDER / f"{case}.json").read_text())
    # Freeze the source bytes across platforms. PROJ versions can round x,y differently,
    # so check numerical identity against a separate projection in this same runtime.
    blob = study.design.scenarios()[0][case][0]
    assert sha256(blob).hexdigest() == record["input_sha256"] == study.HASHES[case]
    lines = blob.splitlines(keepends=True)
    assert len(lines) == len(data.xy) + 1
    raw = lines[0] + b"".join(lines[i - 1] for i in sorted(data.row_ids[keep]))
    assert sha256(raw).hexdigest() == "37d708f55ce4ff7c538eacd29089926902e7c3990526dbabe07b3aa5988e50c9"
    rebuilt = study.design.read_bytes(raw, tmp_path)
    fingerprint = study.design.evidence_fingerprint
    assert fingerprint(rebuilt) == fingerprint(data.subset(keep))
    assert record["background_sha256"] == "3dc24800e7d6c94330bf656353cc4bd43cd648449182f7b550f0112e45e9826c"
    assert record["sites"] == study.SITES[:d] and len(take) == d
    assert record["named_s3"] == [11, 21, 22, 23, 32, 48, 53]
    assert record["flags"] == []
    assert record["screening"]["count"] + record["screen"]["retained"] == 225792
    assert 0 < record["unvisited"]["count"] < record["screen"]["retained"]
    assert record["unvisited"]["proposal_weight"] < .001
    assert record["stability"]["max_screen_shift"] < record["stability"]["min_margin"]
    assert record["stability"]["max_tail_log_shift_if_stable"] < .001
    assert record["stability"]["changed"] == 0
    for level in ("fine", "coarse"):
        assert record[level]["checks"]["passed"]
        assert record[level]["changed_reports"] == 0
        for check in record[level]["diagnostics"].values():
            assert max(check["order_log_difference"]) < .1
            if level == "fine":
                assert max(check["scramble_log_range"]) < .1
    path = study.FOLDER / f"{case}.csv"
    assert sha256(path.read_bytes()).hexdigest() == record["table_sha256"]
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["above_mask"]) for r in rows] == list(range(2**d))
    assert all(r["opposed_refit"] == r["opposed_frozen"] for r in rows)
    assert all(float(r["min_distance_to_cut"]) > float(r["omitted_upper_over_retained"]) for r in rows)
    assert int(rows[209]["opposed_refit"]) == 253
    assert sum(int(r["opposed_refit"]).bit_count() >= 7 for r in rows) == n_tail
    assert sum(float(r["probability"]) for r in rows) == pytest.approx(1, abs=1e-11)
    # Enumerate each seven-site choice without the bit-count weighting shortcut.
    panels = [sum(1 << i for i in k) for k in combinations(range(d), 7)]
    probability = [float(r["probability"]) for r in rows]
    opposed = [int(r["opposed_refit"]) for r in rows]
    fixed = [sum(p for p, m in zip(probability, opposed) if m & s == s) for s in panels]
    p_any = record["fine"]["tails"]["refit_all"][1]
    assert p_any / np.mean(fixed) == pytest.approx(7.99734 if d == 8 else 119.174, rel=1e-5)
    if d == 10:
        p_eight = sum(p for p, m in zip(probability, opposed) if (m & 255).bit_count() >= 7)
        assert p_any / p_eight == pytest.approx(4.41141, rel=1e-5)
    for scope in ("all", "four"):
        eligible = [r for r in rows if scope == "all" or int(r["above_mask"]).bit_count() == 4]
        denom = sum(float(r["probability"]) for r in eligible)
        named = sum(float(r["probability"]) for r in eligible if int(r["opposed_refit"]) & 253 == 253)
        anywhere = sum(float(r["probability"]) for r in eligible if int(r["opposed_refit"]).bit_count() >= 7)
        for update in ("frozen", "refit"):
            key = update + "_" + scope
            expected = [named / denom, anywhere / denom, anywhere / named]
            np.testing.assert_allclose(record["fine"]["tails"][key], expected, rtol=1e-10, atol=0)
            assert np.max(abs(np.log(np.array(expected) / record["coarse"]["tails"][key]))) < .1
            assert min(expected[-1], record["coarse"]["tails"][key][-1]) > 2
    if case == "signed":
        conditional = float(rows[209]["probability"]) / sum(float(r["probability"]) for r in rows
                                                          if not int(r["above_mask"]) & 2)
        assert record["previous"]["fine"]["conditional"] == pytest.approx(conditional, rel=1e-10, abs=0)
        assert abs(record["previous"]["fine"]["log_difference"]) < .1
