"""Check both edges, the family size and single-model recovery with manufactured fields."""

from copy import deepcopy
import json
import math

import numpy as np
import pytest

from benchmarks.wrapped_angular import volume_uncertainty as study
from benchmarks.wrapped_angular.volume_betting import Bracket, WeightedCDF, LIMIT, log_product


def test_endpoint_orientation_and_edge_guard():
    b = Bracket((0.0, 0.026), (None, (-1.0, 0.001)), (1.0e-12, 0.025999999))
    r = study.endpoints("gt100", b, 0.01, 0.023)
    assert r["contains_pilot"] and r["side"] == "unresolved" and r["left_reject_margin"] is None
    assert r["right_reject_margin"] == 0.001
    for problems in (
        Bracket((0.0, 0.026), (None, (-1.0, -0.001)), (1.0e-12, 0.025999999)),
        Bracket((0.0, 0.026), (None, (-1.0, 0.001)), (1.0e-12, 0.025999)),
        Bracket((0.0, 0.026), (None, (-1.0, 0.001)), (1.0e-12, 0.027)),
        Bracket((1.0e-12, 0.026), (None, (-1.0, 0.001)), (1.0e-12, 0.025999999)),
    ):
        with pytest.raises(ArithmeticError):
            study.endpoints("gt100", problems, 0.01, 0.023)
    with pytest.raises(ArithmeticError):
        study.endpoints("gt100", b, 0.01, 0.2)
    assert study.position("log_q975", math.log(101.0), math.inf) == "above"
    assert study.position("log_q975", -math.inf, math.log(99.0)) == "below"
    assert study.position("gt100", 0.025, 0.1) == "unresolved"


def test_unbounded_intervals_and_resumable_files(tmp_path):
    result = dict(source={}, sensitivity=[], estimates=[], intervals=[dict(lower=-math.inf, upper=math.inf)])
    data = study.serialize(result)
    assert json.loads(data)["intervals"] == [{"lower": "-inf", "upper": "inf"}]
    path = tmp_path / "checks" / "case.json"
    with pytest.raises(FileNotFoundError):
        study.compare_or_create(path, data, True)
    assert not path.parent.exists()
    study.compare_or_create(path, data, False)
    for verify in (True, False):
        study.compare_or_create(path, data, verify)
        with pytest.raises(ValueError, match="Mismatch"):
            study.compare_or_create(path, b"altered", verify)
    assert path.read_bytes() == data


def test_round_trip_complete_roster():
    assert len(study.MODELS) * len(study.TARGETS) == study.BUDGET == 189
    data = {}
    for model, (i, j, name) in study.MODELS.items():
        key = dict(case=study.CASES[i][0], shape=study.MODES[j], prior=name)
        rows = [("all", "final"), ("all", "coarse")] + [(str(k), "final") for k in range(4)]
        data[model] = dict(
            source={"model": model},
            sensitivity=[key],
            estimates=[dict(**key, stream=s, resolution=m, log_evidence=0.0) for s, m in rows],
            intervals=[dict(**key, target=t) for t in study.TARGETS],
        )
    result = study.tables(data)
    assert {k: len(v) for k, v in result.items()} == dict(
        estimates=162, sensitivity=27, intervals=189, comparisons=27
    )
    sample = next(iter(data))
    for k in ("estimates", "sensitivity", "intervals"):
        bad = deepcopy(data)
        bad[sample][k].pop()
        with pytest.raises(ValueError):
            study.tables(bad)
    data.pop(sample)
    with pytest.raises(ValueError):
        study.tables(data)


def test_weighted_mixture_matches_conditional_recalculation(monkeypatch):
    n = 53
    monkeypatch.setattr(study, "N", n)
    rng = np.random.default_rng(56789)
    blocks = []
    for _ in range(4):
        draw = dict(
            id=np.arange(n),
            a=rng.normal(0.0, 1.0, n),
            d2=rng.uniform(0.02, 1.0, n),
            offset=rng.uniform(0.0, 2.0, n),
            final=rng.normal(3.8, 1.0, n),
            failed=np.zeros(n, bool),
            selected=np.zeros(n, bool),
        )
        draw.update(coarse=draw["final"].copy(), fine=draw["final"].copy())
        blocks.append(draw)
    old = {k: 0.0 for k in study.TARGETS}
    key = dict(case="fixture", shape="tapered-advection", prior="reference")
    info = {"exact": {"flat": {"log_evidence": 0.0}}}
    r = study.study(key, info, old, blocks)
    assert all(0 < row["relative_ess"] <= 1.0 for row in r["estimates"])
    assert len(r["intervals"]) == 7
    all_draws = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    cdf = WeightedCDF.from_draws(all_draws, key["prior"])
    # At both ends recompute the two tests directly, using complement rather than subtraction.
    row = r["intervals"][3]
    assert row["target"] == "gt100"
    for name, p, upper in (("left", row["lower"], True), ("right", 1 - row["upper"], False)):
        assert 0 < p < 1
        value = log_product(cdf.mass(np.log(100.0), upper), cdf.w, p) - LIMIT
        assert value >= 0 and value == pytest.approx(row[name + "_reject_margin"])
    with pytest.raises(ValueError):
        study.study(key, info, old, blocks[:3])
