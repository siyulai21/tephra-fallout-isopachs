"""Regression and independent arithmetic checks on the St Vincent total-depth record."""
from collections import Counter
from decimal import Decimal

import numpy as np
import pytest

from benchmarks import st_vincent_sequence as seq


def test_replay_and_no_extra_totals(tmp_path):
    seq.run()
    seq.run(tmp_path, write=True)
    seq.run(tmp_path)
    with (tmp_path / "panels.csv").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="panels.csv"):
        seq.run(tmp_path)
    groups = seq.group_labels(seq.records(seq.SRC / "cole-figure10.csv"))
    assert len(groups) == 65
    assert Counter(k for g in groups.values() for k in g) == dict(a=58, b=58, c=58, d=65, e=65)
    with pytest.raises(ValueError, match="Duplicate mark"):
        seq.group_labels([groups["S01"]["a"]] * 2)
    assert seq.number(groups["CP"]["e"], True) is None
    assert seq.number(groups["NC"]["e"], True) is None
    assert seq.number(groups["XB"]["e"], True) is None
    assert seq.number(groups["S01"]["a"]) == 0
    assert seq.number(groups["S18"]["e"]) is None
    with pytest.raises(ValueError, match="Invalid numerical"):
        seq.number(dict(reread_mm="20?", status="clear"))


def test_positive_and_incomplete_arithmetic():
    groups = seq.group_labels(seq.records(seq.SRC / "cole-figure10.csv"))
    s17 = seq.closure(groups["S17"])
    assert s17["complete"] and not s17["unresolved_zero"]
    assert Decimal(s17["e_minus_read_mm"]) == 80-50-25-5-25
    assert s17["excess_beyond_rounding"] and not s17["deficit_beyond_rounding"]
    assert seq.closure(groups["S06"])["unresolved_zero"] == "a"
    assert not seq.closure(groups["S25"])["excess_beyond_rounding"]  # 2 mm vs 2.5 mm tolerance
    assert seq.closure(groups["S27"])["excess_beyond_rounding"]
    assert not seq.closure(groups["S07"])["complete"]  # partial equality is insufficient
    assert seq.closure(groups["S07"])["e_minus_read_mm"] == "0"
    shared = seq.shared_label(groups)
    for owner, pair in shared.items():
        assigned = [key for key, row in pair.items() if "d" in row["labels"]]
        assert assigned == ([] if owner == "unassigned" else [owner])
        assert not pair["S08"]["complete"]
        assert int(pair["S28"]["e_minus_read_mm"]) == (-1 if owner == "S28" else 1)
    with pytest.raises(ValueError, match="shared"):
        seq.closure(groups["S28"], True, "both")


def test_station_ties_and_reconsidered_labels():
    sites = seq.records(seq.DEST / "stations.csv")
    assert len({r["sample"] for r in sites}) == len(sites) == 79
    assert [i for i, r in enumerate(sites, 1) if not r["map_group"]] == [*range(42, 48), *range(71, 80)]
    for i in (53, 54, 58, 59, 60, 61, 63, 64, 65, 69, 70):
        assert sites[i-1]["e_status"] == "cluster" and not sites[i-1]["e_single_mm"]
    assert {i for i, r in enumerate(sites, 1) if r["table_e_minus_both_mm"].startswith("-")} == {16, 27, 28}
    assert Decimal(sites[27]["table_e_minus_both_mm"]) == -32
    assert Decimal(sites[27]["kept_e_minus_both_mm"]) == 4
    assert not sites[0]["table_e_minus_both_mm"]  # U1 printed 0, no difference calculated
    mapped = {r["group"]: r for r in seq.records(seq.DEST / "panels.csv")}
    assert mapped["S18"]["b_mm"] == "20" and mapped["S56"]["b_mm"] == "10"
    assert {s: r["held_panels"] for s, r in mapped.items() if r["held_panels"]} == seq.REVIEW_HOLD
    for key in ("S18", "S56", "S19"):
        assert not mapped[key]["inclusive_e_minus_read_mm"]
        assert not sites[int(key[1:])-1]["table_e_minus_both_mm"]
    assert mapped["S17"]["stable_nearest_panels"] == "abcde"
    assert not mapped["S40"]["stable_nearest_panels"]


def test_adopted_sequence_sources():
    rows = seq.principal_rows(seq.records(seq.AUDIT / "localities.csv"))
    assert len({(r["Lon"], r["Lat"]) for r in rows}) == len(rows) == 73
    totals = [r for r in rows if r["Kind"] == "measurement"]
    assert Counter(r["Reference"].split(", ")[1] for r in totals) == {
        "Fig. 10e": 21, "Fig. 3e caption": 1, "Fig. 3c caption": 1, "Table S1": 2}
    minima = [r for r in rows if r["Kind"] == "lower_limit"]
    assert Counter(r["Reference"].split(", ")[3] for r in minima) == {"U1+U2": 43, "U1": 1, "U2": 4}
    assert all(not r["Thickness"] and Decimal(r["Limit_cm"]) > 0 for r in minima)


@pytest.mark.parametrize("key,change", [
    ("SVG-16", dict(kind="measurement", value_cm="9")),
    ("SVG-28", dict(kept_U1_cm="4")),
    ("SVG-46", dict(decision="Possible repeat of 41.")),
    ("SVG-62", dict(value_cm="28")),
    ("SVG-78", dict(kind="measurement", value_cm="0.007")),
    ("SVG-XA", dict(longitude="-61.236068")),
])
def test_reject_switched_evidence(key, change):
    ledger = seq.records(seq.AUDIT / "localities.csv")
    next(r for r in ledger if r["id"] == key).update(change)
    with pytest.raises(ValueError, match=key):
        seq.principal_rows(ledger)


def test_pair_exchanges_preserve_totals():
    groups = seq.group_labels(seq.records(seq.SRC / "cole-figure10.csv"))
    rows = seq.exchanges(groups)
    assert Counter(r["left"] for r in rows) == {"S07": 4, "S11": 32, "S23": 16}
    viable = {(r["left"], r["swap_panels"]) for r in rows
              if not r["left_rounding_conflict"] and not r["right_rounding_conflict"]}
    assert viable == {("S11", "d"), ("S11", "abce"), ("S23", "a"), ("S23", "bce")}
    for row in rows:
        delta = Decimal(row["left_e_minus_read_mm"]) + Decimal(row["right_e_minus_read_mm"])
        assert delta == {"S07": -3, "S11": -1, "S23": 4}[row["left"]]


def test_context_and_tape():
    groups = seq.group_labels(seq.records(seq.SRC / "cole-figure10.csv"))
    result = seq.site_totals(seq.records(seq.AUDIT / "survey-overlap.csv"), groups)
    frey = result["frey_totals"]
    assert sorted((len(v["samples"]), int(v["total_mm"])) for v in frey.values()) == [(1, 100), (4, 140), (7, 700)]
    assert frey["Jacob's Well"]["e_single_mm"] == ""
    assert int(result["richmond_table"]["subtotal_mm"]) == 5 + 40 + 20 + 20 + 20
    d = np.arange(11.) * 10
    y = (720.-6.*d)/(1.+.002*d)
    f, g = seq.calibration(d, y, True)
    np.testing.assert_allclose(f(d), y, atol=1e-8)
    np.testing.assert_allclose(g(y), d, atol=1e-8)
    t = seq.tape()
    assert t["projective"]["max_delete_one_px"] < 1.1
    for k in ("affine", "projective"):
        lo, hi = t[k]["including_blanket_mm"]
        assert lo < 98 < hi and 90 < lo < hi < 105
        assert max(t[k]["excluding_blanket_mm"]) < 98
