from itertools import permutations
import json

import numpy as np
import pytest
from scipy.stats import spearmanr

from benchmarks import andes_chaiten_retention as retention
from benchmarks.european_airfall import read_csv


def test_synthetic_counterexamples_and_aggregate_units():
    retention.run()
    root = retention.OUT
    evidence = json.loads((root / "check.json").read_bytes())
    paired = evidence["paired"]
    assert paired["plantation_mm"] == pytest.approx(2.413)
    assert paired["grass_mm"] == pytest.approx(.17)
    assert paired["possible_paired_se_bounds_mm"] == pytest.approx([.772, .86])
    assert paired["smallest_exact_two_sided"] == .015625
    assert len(evidence["eligible_gray_sets"]) == 8
    assert [r["group"] for r in read_csv(root / "mass.csv") if r["includes_077"] == "False"] == ["paired_grass"]
    failed = [r["variable"] for r in read_csv(root / "p-values.csv") if r["p_compatible"] == "False"]
    assert failed == ["latitude", "longitude"]
    checked = read_csv(root / "examples.csv")
    assert len(checked) == 6
    for i in range(0, 6, 2):
        low, high = checked[i:i+2]
        assert low["focal_symbol"] == high["focal_symbol"] == "G1"
        assert float(low["focal_demo_mm"]) <= .248 and float(high["focal_demo_mm"]) == 5.32
        assert low["G1"] != high["G1"]
        for k in retention.GEOGRAPHY:
            assert low[k+"_rho"] == high[k+"_rho"]
    counts = read_csv(root / "counts.csv")
    nominal = [r for r in counts if r["map"] == "tips" and r["latitude_multiplier"] == "-1"
               and r["longitude_multiplier"] == "-1"]
    assert [int(r["strict"]) for r in nominal] == [813, 645, 1222]
    assert not any(int(r["with_boundaries"]) for r in counts if r["longitude_multiplier"] == "1")


def test_exact_permutation_reference_including_ties():
    y = np.array([1., 2., 2., 4., 5.])
    scores, frequency, norm = retention.exact_null(y)
    reference = np.array([spearmanr(x, y).statistic for x in permutations(range(len(y)))])
    values = np.repeat(scores, frequency)/np.sqrt(norm)
    np.testing.assert_allclose(np.sort(reference), values, atol=1e-12)
    # A strictly monotone sequence against a random permutation gives a
    # symmetric law and the two-sided probability 2/n! at perfect correlation.
    _, freq, _ = retention.exact_null(np.arange(6))
    assert freq[0] == freq[-1] == 1 and freq.sum() == 720


def test_each_published_rank_example_independently():
    points = read_csv(retention.SOURCE / "figure1.csv")
    positions = retention.geography(points, "tips")*np.array([-1, -1, 1])
    printed = read_csv(retention.SOURCE / "correlations.csv")
    y = {r["figure5"]: r for r in read_csv(retention.OUT / "synthetic.csv")}
    for r in read_csv(retention.OUT / "examples.csv"):
        keys = [r[p["key"]] for p in points]
        assert len(set(keys)) == 15
        pairs = [y[k][r["synthetic"]+"_gray"] for k in keys]
        assert pairs == ["1"]*7+["0"]*8
        ash = np.asarray([float(y[k][r["synthetic"]+"_mm"]) for k in keys])
        for i, name in enumerate(retention.GEOGRAPHY):
            assert printed[i]["variable"] == name
            rho = spearmanr(positions[:, i], ash).statistic
            assert abs(rho-float(printed[i]["rho"])) < .005
            assert rho == pytest.approx(float(r[name+"_rho"]), abs=5.e-9)


def test_replay_protects_the_edition_and_preserves_discrete_tests():
    original = (retention.OUT / "check.json").read_bytes()
    data = json.loads(original)
    summary = data["station_checks"][0]
    summary["age_2008"]["rho"] += 1e-14
    assert retention.verified_diagnostics(original, json.dumps(data).encode())
    assert not retention.verified_diagnostics(original + b" ", original)
    summary["age_2008"]["rho"] += 1e-9
    assert not retention.verified_diagnostics(original, json.dumps(data).encode())
    assert not retention.same_diagnostics({"n": 1}, {"n": True})
    assert not retention.same_diagnostics({"foo": "1"}, {"foo": "2"})
    assert not retention.same_diagnostics([1.0], [float("nan")])
