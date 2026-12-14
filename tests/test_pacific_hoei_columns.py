"""Replay Fig. 3 and verify the alignment algorithm by exhaustive enumeration."""
from hashlib import sha256
from itertools import combinations
import json

import pytest

from benchmarks.european_airfall import read_csv
from benchmarks import pacific_hoei_columns as cols


def table(name):
    return read_csv(cols.OUTPUT/(name+".csv"))


def test_locked_inputs_and_offline_results():
    outputs = cols.build(cols.load())
    for name, data in outputs.items():
        assert (cols.OUTPUT/name).read_bytes() == data
    receipt = json.loads(outputs["receipt.json"])
    assert receipt["protocol_commit"] == "be7df34bd247ef90674ce56e3a3ed38f756e532d"
    assert receipt["sha256_results"] == {k: sha256(b).hexdigest() for k, b in outputs.items() if k.endswith(".csv")}
    assert "12dd35fd67fa892b9e305efedf453beb6ceec0c8ee944c0329fae5bc27b463b5" in receipt["sha256_inputs"].values()


def test_contact_inventory_and_break_conventions():
    sections = cols.sections(cols.load())
    assert len(sections) == 14
    assert sections["L1"].ys == (1285.5, 1086.5, 856, 628)
    assert sections["T4"].heights[:2] == pytest.approx([60.5*200/657, 87*200/657])
    assert sections["T4"].horizontal == pytest.approx(60+393*50/983)
    assert 2090 not in sections["T4"].ys and 1748 not in sections["T3"].ys
    assert set(sections["T5"].ys) >= {2020, 2032.5, 2101, 2141, 2174}
    data = {r["section"]: r for r in table("sections")}
    assert {k for k, r in data.items() if r["basal_interpretation"] == "host"} == {"T1", "T7"}
    assert data["L1"]["whole_drawn_cm"] == "200.0"
    assert data["L1"]["whole_with_added_breaks_cm"] == "600.0"
    for k, r in data.items():
        assert float(r["basal_low_cm"]) < float(r["basal_cm"]) < float(r["basal_high_cm"])
        if k != "L1":
            assert not r["whole_with_added_breaks_cm"]
        if k in ("T1", "T7"):
            assert not r["Ib_drawn_cm"]


def test_directional_and_paired_distances():
    pairs = sorted(table("profile-pairs"), key=lambda r: float(r["distance_cm"]))
    assert len(pairs) == 49
    pair = pairs[0]
    assert (pair["L"], pair["T"]) == ("L4", "T4")
    assert sum(r["best_pair"] == "True" for r in pairs) == 1
    differences = list(map(float, pair["same_index_L_minus_T_cm"].split()))
    assert len(differences) == 15 and max(map(abs, differences)) == pytest.approx(1.578323)
    assert float(pair["distance_cm"]) == pytest.approx(max(map(abs, differences)))
    assert float(pairs[1]["distance_cm"]) > 7


def direct(levels, contacts):
    possible = []
    for tail in combinations(range(2, len(contacts)), len(levels)-2):
        order = (0, 1, *tail)
        gap = max(abs(x-contacts[j]) for x, j in zip(levels, order))
        possible.append((gap, [j+1 for j in order]))
    if not possible:
        return None
    minimum = min(possible)[0]
    tied = [path for gap, path in possible if gap <= minimum+1e-8]
    return minimum, len(tied), min(tied)


def test_exact_score_and_count_including_dominated_prefixes():
    assert cols.align([1, 2, 4, 11], [1, 2, 3, 4, 5]) == (6, 2, [1, 2, 3, 5])
    assert cols.align([1, 2, 3], [1, 2]) is None
    with pytest.raises(ValueError, match="Unordered"):
        cols.align([1, 2, 2], [1, 2, 3])
    sections = cols.sections(cols.load())
    for row in table("kst04")+table("comparisons"):
        values = list(map(float, row["cumulative_cm"].split()))
        contacts = sections[row["section"]].heights
        exact = direct(values, contacts)
        if not exact:
            assert not row["largest_gap_cm"] and row["n_best"] == "0"
            continue
        gap, ties, path = exact
        assert float(row["largest_gap_cm"]) == pytest.approx(gap, abs=1e-8)
        assert int(row["n_best"]) == ties
        assert list(map(int, row["indices"].split())) == path


def test_all_sites_with_prefixes_and_fixed_hypotheses():
    stations = table("stations")
    assert len(stations) == 96
    assert {r["loc_id"] for r in stations if r["n"] == "7"} == {"1", "6", "8", "12", "15"}
    compares = table("comparisons")
    for phase, eligible, paired in [("B", 35, 420), ("D", 11, 121), ("G", 5, 45)]:
        subset = [r for r in compares if r["through"] == phase]
        assert len(subset) == eligible*12 and sum(r["n_best"] != "0" for r in subset) == paired
        for sec in ("L4", "T4"):
            assert [r["loc_id"] for r in subset if r["section"] == sec and r["station_rank"] == "1"] == ["15"]
    assert not {r["section"] for r in compares} & {"T1", "T7"}
    extra = {(r["section"], r["basal_from"], r["through"]): r for r in table("kst04")}
    assert len(extra) == 12
    for sec in ("L4", "T4"):
        assert (float(extra[sec, "KML", "ABCDEFG"]["largest_gap_cm"]) <
                float(extra[sec, "B042", "ABCDEFG"]["largest_gap_cm"]))
        base = extra[sec, "KML", "ABCDEFGJMN"]
        more = extra[sec, "KML", "ABCDEFG[HI]J[KL]MN"]
        assert float(base["plot_sum_cm"]) == 145.891683
        assert float(more["plot_sum_cm"]) == 170.891683
        assert float(base["largest_gap_cm"]) < float(more["largest_gap_cm"])
        assert abs(float(base["drawn_top_less_plot_cm"])) > abs(float(more["drawn_top_less_plot_cm"]))


def test_geography_retains_competing_exposures():
    rows = table("positions")
    assert {r["vent"] for r in rows} == {"opening", "II", "III", "legacy"}
    t4 = {r["key"]: r for r in rows if r["vent"] == "III" and r["section"] == "T4"}
    assert t4["14"]["rank"] == "1" and t4["15"]["rank"] == "2"
    assert t4["B042"]["a_label_or_trial"] == "16"
    assert t4["191211-2"]["total_or_plot_cm"] == "80"
    assert not t4["191211-2"]["a_label_or_trial"]
    assert {r["key"] for r in rows if r["section"] == "L1"} >= {"40", "60", "61", "62", "B060", "B065", "B067"}
