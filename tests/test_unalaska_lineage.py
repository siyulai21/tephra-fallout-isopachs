"""Replay the Unalaska join and independently count repeated numerical records."""

from collections import Counter
import csv
from decimal import Decimal
import json

import pytest

from benchmarks import unalaska_lineage as check
from benchmarks.unalaska_holocene_sources import read


def output(name):
    with (check.OUT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_sheet_rows_remain_distinct():
    files = check.build()
    for name, data in files.items():
        assert (check.OUT / name).read_bytes() == data
    summary = json.loads(files["checks.json"])
    epma = read("epma")
    spots = output("spots.csv")
    assert len(epma) == len(spots) == 2288
    assert [x["row"] for x in epma] == [x["epma_row"] for x in spots]
    pairs = {(r["SampleID"], r["ATNumber"]) for r in read("samples") if r["ATNumber"].strip()}
    assert sum((r["SampleID"], r["ATNumber"]) in pairs for r in epma) == summary["raw_pairs"] == 1043
    assert summary["relation"]["agree"] == 2047
    assert summary["without_field_hyphens"]["agree"] == 2078
    assert sum(summary["relation"].values()) == 2288
    assert len({r["epma_row"] for r in spots if r["conditions"] != "method and date"}) == 85
    assert sum(r["standards"] == "no method" for r in spots) == 175


def test_conflicting_layers_and_lab_rows_are_retained():
    rows = [r for r in output("spots.csv") if r["relation"] == "contradiction"]
    assert [r["epma_row"] for r in rows] == ["1724", "1725", "1726", "1727"]
    for r in rows:
        assert (r["sample_row"], r["at_row"]) == ("274", "263")
        assert (r["layers_by_sample"], r["layers_by_at"]) == ("1415", "1463")
        assert r["conditions"] == r["standards"] == "no method"
    horizons = {r["sample"]: r for r in output("horizons.csv") if r["method"] == "2016_2"}
    assert Decimal(horizons["15MKJRS504G"]["high"]) < Decimal(horizons["15MKJRS504AG"]["low"])
    ambiguous = [r for r in output("spots.csv") if r["sample"] == "16MAKJV-117-03"]
    assert len(ambiguous) == 19 and all(r["relation"] == "neither" for r in ambiguous)


def test_same_identifier_and_same_composition_are_different_tests():
    rows = output("pairs.csv")
    assert Counter(r["match"] for r in rows) == {"chemistry": 17, "point": 11, "chemistry and point": 8}
    cols = "SiO2 TiO2 Al2O3 FeOT MnO MgO CaO Na2O K2O P2O5 Cl".split() + ["Original Total"]
    # All 25 pairs repeat the complete chemistry, even as source strings.
    counts = Counter(tuple(r[k] for k in cols) for r in read("epma"))
    assert Counter(counts.values()) == {1: 2238, 2: 25}
    assert {r["sample_a"] for r in rows if "chemistry" in r["match"]} == {
        "23MKJFL566C",
        "23MKJFL566D",
        "23MKJFL566E",
    }


def test_repeated_blocks_and_point_key_sensitivity():
    from itertools import combinations

    rows = read("epma")
    by_number = {int(r["row"]): r for r in rows}
    for first, second, n in [(976, 993, 13), (1010, 1025, 5), (1030, 1037, 7)]:
        for i in range(n):
            assert check.chemistry(by_number[first + i]) == check.chemistry(by_number[second + i])
    literal = check.split_rows(rows, lambda r: tuple(r[k] for k in check.META))
    pairs = [pair for group in literal.values() for pair in combinations(group, 2)]
    assert len(pairs) == 18
    assert sum(check.chemistry(a) == check.chemistry(b) for a, b in pairs) == 7
    short = check.split_rows(rows, lambda r: check.point(r)[:3] + check.point(r)[4:])
    assert sum(len(g) * (len(g) - 1) // 2 for g in short.values()) == 22
    assert len({check.specimen(r["SampleID"]) for r in rows}) == 128
    assert len({check.lab(r["ATNumber"]) for r in rows if r["ATNumber"].strip()}) == 127
    assert len({(check.specimen(r["SampleID"]), check.lab(r["ATNumber"])) for r in rows}) == 130


def test_effect_on_exploratory_population_mixture():
    raw = [p for p in read("epma") if p["SampleID"] == "23MKJFL566E"]
    assert len(raw) == 19
    picked = {p["SiO2"]: p for p in raw}
    assert len(picked) == 12
    assert (
        sum(p["PopulationID"] == "p2" for p in picked.values())
        == sum(p["PopulationID"] == "p2" for p in raw)
        == 5
    )
    change = sum(float(k) for k in picked) / len(picked) - sum(float(p["SiO2"]) for p in raw) / len(raw)
    assert change == pytest.approx(1.43544, abs=1e-5)


def test_never_join_blank_keys_or_resolve_collisions_by_order():
    assert check.lab(" aT3627 ") == "AT-3627"
    assert check.lab(" ") == ""
    with pytest.raises(ValueError):
        check.lab("A-3627")
    empty = {"ATNumber": ""}
    assert not check.unique_index([empty, empty], "ATNumber", check.lab)
    group = [{"SampleID": "117-03"}, {"SampleID": "11703"}]
    assert len(check.unique_index(group, "SampleID", check.specimen)) == 2
    with pytest.raises(ValueError, match="normalize"):
        check.unique_index(group, "SampleID", check.unhyphenated)
    assert check.unhyphenated("117-008") != check.unhyphenated("117-08")


def test_chlorine_missing_is_not_zero_and_native_rows_need_not_be_consecutive():
    first = dict(read("epma")[0], Cl="", row="1397")
    second = dict(first, Cl="0", row="1399")
    third = dict(first, PointID="19", row="1400")
    assert check.collisions([second, third, first]) == {(1397, 1399): {"point"}, (1397, 1400): {"chemistry"}}
    with pytest.raises(ValueError, match="Missing or invalid"):
        check.chemistry(dict(first, FeOT="NaN"))
