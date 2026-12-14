"""Arithmetic and evidence tests. No network, source scans, sampling or fitting."""

from collections import Counter
from dataclasses import replace
from fractions import Fraction as Q
from itertools import product
from xml.etree import ElementTree

import pytest

from benchmarks import aniakchak_1931_sieve as study
from benchmarks import aniakchak_1931_sieve_field as positions
from benchmarks import aniakchak_1931_sieve_mass as mass
from benchmarks import aniakchak_1931_sieve_quantiles as quant
from benchmarks import aniakchak_1931_sieve_sources as source


def records(name):
    return source.read(source.BASE/(name+".csv"))


def example(page):
    row, = (r for r in records("readings") if r["page"] == str(page))
    return mass.Sample.from_row(row)


def test_immutable_inputs_and_visual_changes():
    pins = {
        "PLAN.md": "9fc3047cc4ddbc64a50f2f594cbff1f5b6388dc5588f0edfbc88a0eb4fd8d8c4",
        "readings.csv": "2c5c68b6371c0103141b876bcffd10da07a3caa569639110d87fc9aace85890b",
        "independent.csv": "b1c41128e38d6217569f1e8c99e8b7ca5abc27b4bbbf950b43c2a435ded94e86",
        "text-layer.csv": "5d2917f8d18bd71946676298a27cbf2ee240db03c91db3f8b800d9fb372380e6",
        "visual.csv": "ad3f0c884159ff49ca18625fbb6742bd20b7ebff1e31c7c4619d94474ae389c7",
        "plates.csv": "d57fa68d446491c3de329a1bd500f99161232503af7be1720d125edd7cad2f13",
        "table7.csv": "9ef2149bf0e36b1eabec14dc8fc146a53c889674d13df96e2a189737e2937c32",
        "appendixA.csv": "86d98e12fcb4b40806e0bcc73443b585425d38a3554e7237920f4c503000ce68",
        "archive.csv": "ad24eec38e090b08203d85a044f022bf856f6b1b08c111b7257424ad025f618a",
    }
    for file, expected in pins.items():
        assert source.digest(source.BASE/file) == expected
    rows = source.check()
    assert Counter(r["layout"] for r in rows) == {"wide": 37, "narrow": 34}
    assert Counter(r["exposure"] for r in rows) == {"discovery": 2, "also-seen": 6, "transfer": 63}
    edits = records("visual")
    assert Counter(r["cell"] for r in edits) == {"id": 12, "phi16": 3, "c19": 1}
    with pytest.raises(ValueError, match="Unexpected correction"):
        source.resolved(records("text-layer"), edits+edits[:1])
    edits[0]["text_layer"] = "wrong"
    with pytest.raises(ValueError, match="Recheck text layer"):
        source.resolved(records("text-layer"), edits)


def test_distinct_fields_and_conflicting_summary():
    rows = records("readings")
    assert positions.duplicates(rows) == [[174, 196]]
    fields = {int(r["page"]): r for r in positions.field(rows)}
    assert Counter(r["linked_unit"] for r in fields.values()) == {
        "T1": 21, "T2": 42, "T3": 3, "": 5}
    assert fields[218]["status"] == "ambiguous"
    assert fields[219]["status"] == fields[215]["status"] == "missing"
    assert fields[234]["site"] == "73" and not fields[234]["mp164"]
    assert fields[167]["mp164"] == "ANI-07C"
    assert all(fields[p]["status"] == "duplicate" for p in (174, 196))
    assert {r["layer"] for r in records("appendixA") if r["status"] == "duplicate"} == {"F-II", "V"}
    issues = {r["id"]: r for r in positions.concordance(rows) if r["unequal"]}
    assert len(issues) == 14 and issues["ANI-16EE"]["sigma_table7_minus_B"] == "-0.22"
    assert Counter(k for r in issues.values() for k in r["unequal"].split()) == {
        "md": 8, "F": 7, "sigma": 11}


def test_discovery_arithmetic_and_counterfactual_weight():
    s = example(200)
    assert s.P == 7 and s.S == s.weight == Q("100.985")
    direct = mass.distribution(s, "raw_S")
    normalized = mass.distribution(s, "squared_S")
    q = 7/Q("100.985")
    assert direct[-1] == q and normalized[-1] == q*q
    assert normalized[10] == direct[10]*(1+q)
    assert mass.hit(100*mass.passing(direct, 11), Q("28.60"))
    assert not mass.hit(100*mass.passing(normalized, 11), Q("28.60"))
    assert mass.hit(100*normalized[-1], Q("0.48"))
    assert mass.implied(replace(s, pan=q*q))["relative"] == q/(1+q)
    assert mass.implied(replace(s, pan=q))["relative"] == 1
    result = mass.implied(example(205))
    assert result["total_if_P_unbounded"] is True and result["coarse_if_P_g"] is None
    assert result["relative_high"] < mass.implied(example(186))["relative_low"]
    assert mass.implied(example(219))["subtract_high_g"] < mass.implied(example(177))["subtract_low_g"]


def test_no_silent_total_repair_or_terminal_point():
    s = example(209)
    assert mass.cumulative(s, "expanded_S") == mass.cumulative(s, "squared_S")
    x = replace(s, weight=s.S+10)
    assert mass.mass_balance(x)["interval"] is False
    assert mass.cumulative(x, "expanded_W")[-1] < 1 == mass.cumulative(x, "squared_W")[-1]
    assert mass.cumulative(x, "raw_W")[-1] == x.S/x.weight
    assert mass.distribution(replace(s, weight=Q()), "raw_W") is None
    empty = replace(s, masses=(Q(),)*20)
    assert mass.curve_row(empty, "squared_S")["n"] == 0
    assert mass.implied(empty) is None
    assert mass.distribution(replace(s, masses=(Q(),)*19+(Q(3),)), "retained") is None
    assert mass.box(Q()) == (0, Q(1, 2000))
    assert mass.hit(Q("1.005"), 1)
    assert mass.shared(Q("1.005"), Q("1.015"))
    assert not mass.shared(Q("1.0051"), Q("1.0151"))


def test_enclosures_cover_perturbed_masses():
    s = example(200)
    # Every constituent is varied by a half-place. Extremes cover
    # independent changes of coarse, retained ash, pan and total.
    for signs in product((-1, 1), repeat=4):
        grains = tuple(max(0, g + mass.G*signs[(i >= 11)+(i == 19)])
                       for i, g in enumerate(s.masses))
        t = replace(s, masses=grains, weight=s.weight+mass.G*signs[-1])
        for rule, cut in product(mass.RULES, (11, 19)):
            low, high = mass.tail_bounds(s, rule, cut)
            assert low <= mass.passing(mass.distribution(t, rule), cut) <= high


def test_percentiles_on_plateaus_and_open_ends():
    # Coordinates of first four boundaries are -5, -4.5, -4, -3.5.
    curve = (Q(1, 10),)*3+(Q(7, 10),)*16+(Q(1),)
    coarse, mid, fine = [quant.cross(curve, t) for t in (5, 50, 95)]
    assert coarse.phi("closed") is None and coarse.phi("extend") == Q("-5.25")
    assert coarse.phi("clip") == -5 and not coarse.permits(-3)
    assert quant.cross(curve, 10).index == 0
    assert mid.index == 3 and mid.phi("closed") == -4+Q(1, 3)
    assert fine.phi("closed") is None and fine.phi("clip") == 4
    assert fine.phi("extend") == 4+Q(5, 12) and fine.permits(Q("4.81"))
    assert quant.sorting((None, 0, 1, 2, 3)) is None
    assert quant.sorting((Q(-4), Q(-2), None, Q(2), Q(4))) == 1+Q(40, 33)
    assert quant.sorting((Q(-4), Q(-2), None, Q(2), Q(4)), True) == 0


def test_transferred_rule_and_exception_pages():
    study.run()
    scores = records("curve-summary")
    full = {r["rule"]: r for r in scores if r["cohort"] == "all"}
    assert (full["raw_S"]["hits"], full["squared_S"]["hits"]) == ("230", "1420")
    assert full["raw_S"]["pan_interval"] == "0"
    assert full["retained"]["complete"] == "2"
    assert [(r["cohort"], r["hits"]) for r in scores if r["rule"] == "squared_S"] == [
        ("all", "1420"), ("also-seen", "120"), ("discovery", "40"),
        ("omit-16E", "1400"), ("omit-16EE", "1400"), ("omit-both", "1380"),
        ("transfer", "1260")]
    miss = {(int(r["page"]), int(r["target"])) for r in records("quantiles")
            if r["rule"] == "squared_S" and r["closed_match"] == "0"}
    assert miss == {(206, 84), (211, 84), (230, 5)}
    assert all(r["interval"] == "1" for r in records("mass"))
    assert all(r["difference_interval"] == "1" and r["plus_interval"] == "0"
               for r in records("signs"))
    assert all(r["match"] == ("1" if r["first_index"] == "11" and
                              r["rule"] in ("raw_S", "raw_W") else "0")
               for r in records("passing"))
    paired = {int(r["page"]): r for r in records("paired")}
    assert not paired[186]["diameter_ratio"]
    assert 3.96 < float(paired[188]["diameter_ratio"]) < 3.97
    assert -10.602 < float(paired[177]["d_F_pp"]) < -10.600
    root = ElementTree.parse(source.BASE/"curves.svg")
    assert len(root.findall(".//{*}polyline")) == 8
    assert all(len(node.get("points").split()) == 19 for node in root.findall(".//{*}polyline"))
