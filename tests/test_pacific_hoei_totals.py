from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product

import pytest

from benchmarks import pacific_hoei_contacts as contacts
from benchmarks import pacific_hoei_totals as totals


def table(name):
    return totals.read_table(f"whole-check/{name}.csv")


def test_capacity_including_ties_against_all_injections():
    for n in (2, 3):
        for lower in product(range(3), repeat=n):
            for upper in product(range(3), repeat=3):
                trials = [[max(0, l-u) for l, u in zip(lower, order, strict=True)]
                          for order in permutations(upper, n)]
                short, t, needed, available, extra = totals.capacity(lower, upper)
                assert needed == sum(v >= t for v in lower)
                assert available == sum(v >= t for v in upper)
                assert short == max(0, needed-available) == min(sum(v > 0 for v in row) for row in trials)
                assert extra == min(map(max, trials))
    with pytest.raises(ValueError):
        totals.capacity([0, 1], [2])


def test_half_ticks_and_compatible_subsets():
    assert totals.interval(0, 20, 1) == (0, 1)
    assert totals.interval(2, 20, 1) == (3, 5)
    beds = {"A": (1, 2), "B": (2, 4)}
    assert list(totals.compatible_subsets(beds, (2, 3))) == ["A", "B", "AB"]
    assert list(totals.compatible_subsets(beds, (0, 0))) == ["empty"]


def test_all_alignment_choices_and_order_free_witness():
    rows = table("capacity")
    assert Counter(r["rule"] for r in rows) == {"plots": 46, "cm": 46, "suffix": 46}
    for r in rows:
        assert int(r["short_32"]) == int(r["required"])-int(r["available"])
        assert r["short_32"] == ("3" if r["rule"] == "cm" else "1")
        assert r["short_32_of_101"] == r["short_52_of_52"] == "0"
    stations = table("stations")
    assert [s["site"] for s in stations if float(s["lower_without_DF_cm"]) < 17.9] == ["ASAH02", "HRN01"]
    assert sum(float(s["hs_upper_cm"]) >= 17.9 for s in stations) == 29
    assert [s["site"] for s in stations if float(s["excess_cm"]) > 0] == ["TKGH01"]
    assert [s["site"] for s in stations if float(s["suffix_excess_cm"]) > 0] == ["ASAH02", "TKGH01"]
    # A counterexample if HS ordinal 33 joins the roster. Check both sides of a swap.
    hs = totals.read_table("magill-review/whole-sequence.csv")
    assert hs[32]["site"] == "YZK01"
    marks = [r for r in totals.read_table("magill-review/phase-marks.csv") if r["loc_id"] == "49"]
    assert len(marks) == 1 and marks[0]["phase"] == "A"
    assert float(marks[0]["cm_from_axis"]) < float(stations[13]["hs_upper_cm"])
    assert float(hs[32]["measured_axis_cm"]) > float(stations[13]["lower_cm"])


def test_tkgh_subset_depends_on_the_position_of_the_missing_f():
    panels, _ = totals.plots.ps_panels(totals.plots.records())
    hs = totals.interval(20, 5500, totals.HS_WIDTH)
    results = Counter()
    for d, omit in product(range(2), range(23)):
        beds = totals.measured(panels, d, omit, [18])[18]
        subsets = tuple(totals.compatible_subsets(beds, hs))
        results["F" in beds, subsets] += 1
        assert subsets == (("DEF",) if omit > 8 else ())
    assert results == {(True, ("DEF",)): 28, (True, ()): 16, (False, ()): 2}


def test_map_competition_and_ambiguity():
    geo = table("neighbours")
    assert len(geo) == 64
    for datum, close in (("Tokyo", 14), ("WGS84", 4)):
        rows = [r for r in geo if r["datum"] == datum]
        assert sum(r["pass_500m"] == "True" for r in rows) == close
        assert sum(r["pass_1000m"] == "True" for r in rows) == 14
        assert [(r["A_mark"], r["B_mark"], r["pass_1000m"]) for r in rows if r["loc_id"] in ("9", "18")] == [
            ("A012", "B012", "True"), ("A038", "B063", "True")]
        assert next(r for r in rows if r["site"] == "DND")["paired"] == "False"
    tests = table("alternatives")
    assert {(r["loc_id"], r["compatible_plot_subsets"]) for r in tests} == {
        ("9", "A"), ("18", "DEF")}
    assert [r["test_cm"] for r in tests if r["hits_own_tick"] == "True"] == ["15.3"]
    assert not next(r for r in tests if r["test_cm"] == "153.0")["compatible_HS_ordinals"]


def test_ordered_matches_against_direct_search():
    for labels in product((1, 3), repeat=3):
        for drawn in product((1, 2, 3), repeat=5):
            def score(path):
                return max(abs(value-drawn[k-1]) for value, k in zip(labels, path, strict=True))

            gap, path = contacts.best(labels, drawn)
            assert path[0] == 1 and tuple(sorted(set(path))) == path
            assert score(path) == gap == min(score((1, *tail)) for tail in combinations(range(2, 6), 2))
    assert contacts.best([2, 4], [1]) == ("", ())


def test_contacts_share_endpoints_and_reset_over_unmatched_bands():
    assert contacts.contact_shift([3, 3], [4, 4], [1, 2], 200) == 1
    assert contacts.contact_shift([3, 3], [4, 2], [1, 2], 200) == Fraction(1, 2)
    assert contacts.contact_shift([3, 3], [4, 5, 4], [1, 3], 200) == Fraction(1, 2)
    with pytest.raises(ValueError, match="ordering"):
        contacts.contact_shift([3, 3], [6, 1, 6], [1, 3], 200)


def test_grouped_profiles_and_basal_alternatives():
    rows = table("profiles")
    assert len(rows) == 24 * 13
    ranked = sorted((float(r["gap_cm"]), r["section"], r["site"]) for r in rows if r["path"])
    assert len(ranked) == 210
    assert ranked[:2] == [(0.700152, "T6", "TKGH01"), (1.476408, "T1", "ASAH02")]
    assert min(float(r["literal_gap_cm"]) for r in rows if r["path"]) > 4
    best = min((r for r in rows if r["reduced_path"]), key=lambda r: float(r["reduced_gap_cm"]))
    assert (best["site"], best["section"], best["reduced_path"]) == ("TKGH01", "T6", "1 4 5 6 8")
    results = table("contacts")
    assert [(r["section"], r["case"], r["within_two_px"]) for r in results] == [
        ("T1", "separate", "False"), ("T1", "A_plus_group", "True"),
        ("T1", "group_only", "True"), ("T6", "separate", "True")]
    assert results[-1]["labels"] == "8 2 10 3 35 80"
    assert results[-1]["path"] == "1 4 5 6 8 9"
    # A necessary condition before sharing contacts. Two endpoints can move at most four pixels apart.
    t6 = contacts.columns.sections(contacts.columns.load())["T6"]
    drawn = contacts.bands(t6)
    paths = [(1, *tail) for tail in combinations(range(2, 10), 5)]
    labels = [8, 2, 10, 3, 35, 80]
    assert [p for p in paths if all(abs(drawn[k-1]-v)*t6.ruler <= 800
                                    for k, v in zip(p, labels, strict=True))] == [(1, 4, 5, 6, 8, 9)]
    # Exploratory rounding counterexample. The source does not report 9.7 cm.
    t1 = contacts.columns.sections(contacts.columns.load())["T1"]
    shifted = contacts.contact_shift([1, Fraction("9.7"), 15, 35], contacts.bands(t1), [1, 2, 3, 4], t1.ruler)
    assert shifted == Fraction("1.93225")


@pytest.mark.parametrize("audit", [totals, contacts])
def test_source_replay(audit):
    for path, data in audit.build().items():
        assert path.read_bytes() == data
