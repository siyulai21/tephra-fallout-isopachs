"""Verify laboratory crosswalks and the six-case stress test without a slow fit."""
from collections import Counter

import numpy as np
import pytest

from benchmarks import mazama_influence as influence
from benchmarks import mazama_labels as labels
from benchmarks import mazama_window as window


def table(name, key):
    return window.inventory.index(window.inventory.rows(window.STUDY / name), key)


def test_spot_labels():
    labels.run(None)
    rows = list(labels.spots())
    assert Counter(r["table"] for r in rows) == {"S6": 411, "S9": 340}
    glass = {r["row"]: r for r in rows if r["table"] == "S6"}
    assert [i for i, r in glass.items() if "unit" in r["flags"]] == list(range(251, 282))
    assert [i for i, r in glass.items() if "prefix" in r["flags"]] == [271, 272, 273, 373]
    assert [i for i, r in glass.items() if "repeat_row" in r["flags"]] == [37, 38, 39]
    assert Counter(r["kind"] for r in glass.values() if "low_total" in r["flags"]) == {"gms": 26, "mi": 72}
    assert [r["row"] for r in rows if "no_S1" in r["flags"]] == list(range(4, 23))
    assert ("subunit", "glass", "NLPU") in set(labels.selections(glass[251]))
    assert not any(policy.startswith("consistent") for policy, _, _ in labels.selections(glass[251]))
    rims = [r for r in rows if r["kind"] in ("phr", "mlr") and 35 <= r["an"] <= 45]
    assert [r["row"] for r in rims if r["ppm"] > 2000] == [21, 82, 124, 171, 300, 316, 321, 336, 339]


def test_scenarios_and_unchanged_sites(published_artifacts):
    receipts = table("refits.csv", "case")
    sites = table("medians.csv", "site")
    summaries = table("influence.csv", "case")
    context = influence.prepare()
    _, sections, _, _, ids = context
    assert set(sites) == set(ids)
    assert set(receipts) == set(influence.SIZES)
    assert set(summaries) == (set(receipts) - {"base"}) | {"signed"}
    predictions = {c: np.array([float(sites[k][c + "_cm"]) for k in ids])
                   for c in ("signed", *receipts)}
    np.testing.assert_allclose(predictions["base"], predictions["signed"], rtol=1e-8, atol=0)
    for case in receipts:
        data, meta = influence.variant(case, context)
        assert meta["input_sha256"] == receipts[case]["input_sha256"]
        assert len(data.xy) == int(receipts[case]["count"])
        assert influence.packet.effective_mode(data.xy, influence.LAT) == "crosswind-polar"
        assert float(receipts[case]["min_relative_ess"]) >= .1
        assert float(receipts[case]["max_ep_residual"]) < 3e-6
        assert float(receipts[case]["screen_retained"]) >= .99998
        assert float(receipts[case]["log_evidence_scramble_range"]) < .1
    for result in influence.summarize(context, predictions):
        for key, value in result.items():
            archived = summaries[result["case"]][key]
            if key in ("case", "max_site") or value == "":
                assert archived == value
            else:
                assert float(archived) == pytest.approx(float(value), abs=2e-6)
    assert influence.changes("pairs", sections)["Y1990-A107"] == "745"
    assert "Y1990-A086" not in influence.changes("pairs", sections)
    assert "Y1990-A107" not in influence.changes("plain", sections)
    for case, decreases, increases in (("pairs", 6, 29), ("plain", 20, 47), ("cap", 0, 0)):
        changed = influence.changes(case, sections)
        fixed = [float(v[case+"_cm"])/float(v["base_cm"]) for k, v in sites.items() if k not in changed]
        assert sum(r <= .9 for r in fixed) == decreases
        assert sum(r >= 1.1 for r in fixed) == increases
