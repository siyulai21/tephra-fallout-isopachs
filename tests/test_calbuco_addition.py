"""Checks of the two upper limits in the retrospective Calbuco comparison."""
import json
from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from benchmarks.wrapped_angular import calbuco_addition as study
from benchmarks.wrapped_angular import calbuco_bivariate as check


def test_scope_of_monotonicity():
    def event(a, b, c):
        return a < .01 and b < .01 and c > 1

    for x in product((0., .009, .01, .5, 1., 1.1), repeat=3):
        pair = max(x[:2]) < .01
        for increments in product((0., .01, 1.1), repeat=3):
            assert not event(*np.add(x, increments)) or pair
        assert event(x[0], x[1], x[2] + 1.1) == pair
    # Counterexample when one amount can decrease.
    assert event(*np.add([.011, .009, 1.1], [-.002, 0., 0.]))


@pytest.mark.parametrize("a,b,rho", [
    (0, 0, -.99), (0, 0, .99), (-5, -3, 0), (-6, -6, .5), (-5, -4, -.3),
    (1, 2, -.7), (-4, -6, .8), (-2, 2, -.4), (-7, -8, .05),
])
def test_plackett(a, b, rho):
    if a == b == 0:
        expected = .25 + np.arcsin(rho) / (2 * np.pi)
    elif rho == 0:
        expected = ndtr(a) * ndtr(b)
    else:
        def density(x):
            return np.exp(-.5 * x*x) / np.sqrt(2 * np.pi) * ndtr((b - rho*x) / np.sqrt(1-rho*rho))
        expected = quad(density, -np.inf, a, epsabs=1e-120, epsrel=1e-12)[0]
    assert check.plackett(a, b, rho, 64) == pytest.approx(np.log(expected), abs=1e-9)


def test_seven_stay_out_and_only_two_enter_numerator(calbuco_metadata_engine):
    data, keep, joint, positions = study.membership()
    assert len(data.xy) == 205 and len(joint.xy) == 200 and len(keep) == len(positions) == 198
    for key, values in vars(data).items():
        np.testing.assert_array_equal(getattr(joint, key)[positions], values[keep])
    assert set(data.row_ids) - set(data.row_ids[keep]) == {9, 18, 19, 20, 28, 43, 48}
    assert set(joint.row_ids) - set(data.row_ids[keep]) == {18, 19}


def test_numerical_replay_rejects_adjacent_float_in_projection(monkeypatch, calbuco_metadata_engine):
    data, keep, joint, positions = study.membership()
    local = study.evidence_fingerprint(data.subset(keep))
    monkeypatch.setattr(study, "edition", lambda: ({"training_sha256": local}, None))
    monkeypatch.setattr(study, "membership", lambda: (data, keep, joint, positions))
    assert study.prepare()[0] is data
    data.xy[keep[0], 0] = np.nextafter(data.xy[keep[0], 0], np.inf)
    with pytest.raises(ValueError, match="Training fingerprint changed"):
        study.prepare()


def test_reported_ceiling_and_decision():
    ratio, direct = [json.loads((study.FOLDER / file).read_text()) for file in ("addition.json", "bivariate.json")]
    base, earlier = study.edition()
    assert ratio["training_sha256"] == direct["training_sha256"] == base["training_sha256"]
    assert ratio["design_sha256"] == study.PLAN
    assert ratio["components_sha256"] == direct["components_sha256"] == base["models"]["train"]["ordered_ids_sha256"]
    assert ratio["retained"] == 933 and ratio["retained"] + ratio["omitted"] == 225792
    assert ratio["training_seeds"] == base["seeds"] and direct["seeds"] == check.SEEDS
    assert set(direct["seeds"]).isdisjoint(base["seeds"])
    supplied = base["location_blind"]["probabilities"]
    np.testing.assert_allclose([ratio["control_pair"], ratio["control_triple"], ratio["unmodified_triple"]],
                               [np.prod(supplied[1:3]), np.prod(supplied[1:4]),
                                np.exp(earlier["14"]["subsets"]["april30"]["log_joint"][0])], atol=0)
    estimates = []
    for level, power in [("coarse", 12), ("fine", 14)]:
        r, b = ratio[level], direct[level]
        assert r["power"] == b["power"] == power
        assert r["training"]["passed"] and r["numerator"]["passed"] and b["checks"]["passed"]
        d, n = r["log_averages"]
        assert d == pytest.approx(base[level]["log_average_evidence"]["train"], abs=1e-7)
        assert n - d == pytest.approx(r["log_probability"], abs=1e-12)
        upper = ratio["log_upper_mass"]
        shifts = [-np.logaddexp(0., upper["train"]-d), np.logaddexp(0., upper["pair"]-n)]
        np.testing.assert_allclose(r["screening_log_shift"], shifts)
        assert np.max(np.abs(shifts)) < .0001
        assert abs(b["log_change_32"]) < 1e-8 and abs(b["log_change_diagonal"]) < 1e-6
        for record in (r, b):
            assert len(record["log_by_seed"]) == 8
            assert record["log_range"] == pytest.approx(np.ptp(record["log_by_seed"])) and record["log_range"] < .1
            estimates.append(record["log_probability"])
            assert np.exp(record["log_probability"] + shifts[1]) * 2 < ratio["control_triple"]
    assert np.ptp(estimates) < .1
    p = np.exp(ratio["fine"]["log_probability"])
    assert 1678 < p / ratio["unmodified_triple"] < 1680
    assert 12.7 < ratio["control_triple"] / p < 12.8
