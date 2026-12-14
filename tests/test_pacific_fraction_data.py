"""Check the source masks before fitting any model of a covered component."""
from collections import Counter
from decimal import Decimal
import json

import pytest

from benchmarks import pacific_fraction_data as f


@pytest.fixture(scope="module")
def frame():
    return f.source_frame()[0]


def test_partitions_and_screen(frame):
    assert len(frame["pairs"]) == 133
    assert len(frame["locations"]) == 400
    assert len(frame["links"]) == 467
    pairs = {(r["panel"],r["site"]):r for r in frame["pairs"]}
    for r in pairs.values():
        a,d,c = (Decimal(r[k]) for k in ("first_cm","second_cm","total_cm"))
        assert a+d == c and min(a,d)>0
        assert (r["supplied"] == "first and whole") == (r["panel"] == "whole")
    assert pairs[("pollena","DV472-307")]["total_cm"] == "12"
    assert pairs[("pollena","DV472-147")]["role"] == "erosion"
    assert pairs[("opening","HO-A-028")]["total_cm"] == "4.5"
    assert pairs[("whole","HO-A-028")]["total_cm"] == "118"
    assert pairs[("whole","HO-A-006")]["second_cm"] == "485"
    assert pairs[("whole","MY84-B062")]["role"] == "conflict"
    assert pairs[("opening","GS732-011130-1")]["role"] == "valley"
    assert pairs[("opening","GS732-031029-2")]["total_cm"] == "25"
    assert {k for p,k in pairs}.isdisjoint({
        "MY84-B060","HO-A-040","HO-A-084","DV472-146","DV472-288","DV472-036","GS732-090913-2",
        "GS732-200329-2","GS732-011202-1","GS732-011202-2"})
    alternate = {(r["panel"],r["site"]):r for r in frame["alternate"]}
    assert len(alternate) == 6
    assert alternate[("whole","GS732-031029-2")]["total_cm"] == "190"
    assert alternate[("opening","GS732-031029-2")]["total_cm"] == "35"
    assert alternate[("whole","MY84-B026")]["total_cm"] == "265"
    assert alternate[("whole","MY84-B054")]["first_cm"] == "2"
    assert alternate[("whole","MY84-B075")]["first_cm"] == "2"
    assert alternate[("opening","HO-A-028")]["total_cm"] == "5"
    with pytest.raises(ValueError,match="positive partition"):
        f.pair("whole","invalid","primary","18",whole="18",source="fixture")


def test_guard_across_reports_and_measurement_classes(frame):
    loc = f.subset(frame["locations"],"site")
    raw = f.subset(f.fuji("miyaji-review/marks"),"mark")["B026"]
    assert float(raw["longitude"]) == loc["MY84-B026"]["longitude"]
    assert float(raw["latitude"]) == loc["MY84-B026"]["latitude"]
    for key in ("primary","wide"):
        for peers in (["MY84-B026","MY84-A024","HO-A-012"],
                      ["GS732-011130-1","HO-A-002","MY84-B055","MY84-B057"],
                      ["GS732-031101-1","HO-A-006"],
                      ["MY84-B067","HO-A-061","HO-A-062","MY84-B065","HO-A-060"],
                      ["DV472-147","DV472-111"]):
            assert len({loc[k][key] for k in peers}) == 1
    exposures = Counter(v["primary"] for v in loc.values() if v["region"] == "Italy")
    assert exposures["DV472-150"] == 12


def test_all_training_exclusions_and_exact_controls(frame):
    loc = f.subset(frame["locations"],"site")
    main = {p:{r["site"] for r in frame["pairs"] if r["panel"] == p and r["role"] == "primary"}
            for p in f.PANELS}
    groups = {p:set() for p in f.PANELS}
    assert len(frame["targets"]) == 437
    for task in frame["targets"]:
        group = "wide" if task["design"] == "wider" else "primary"
        held = task["held"]
        active = task["members"].split()
        assert len(active) == len(set(active)) == task["n"]
        assert held not in active and set(active) <= main[task["panel"]]
        excluded = set(task["excluded_from_panel"].split())
        assert held in excluded and not excluded.intersection(active)
        assert excluded.union(active) == {r["site"] for r in frame["pairs"] if r["panel"] == task["panel"]}
        assert set(task["protected_locations"].split()) == {k for k in loc if loc[k][group] == loc[held][group]}
        assert all(loc[k][group] != loc[held][group] for k in active)
        assert all(loc[k][group] == loc[held][group] for k in task["tied_exclusions"].split())
        if task["design"] == "registered" and task["role"] == "primary":
            groups[task["panel"]].add(task["group"])
        if task["design"] == "strict":
            assert {"DV472-101","HO-A-028","HO-A-046","MY84-B026","MY84-B054","MY84-B075"}.isdisjoint(
                [held,*active])
    assert [len(groups[p]) for p in f.PANELS] == [30,31,30]
    assert min(t["groups"] for t in frame["targets"]) == 20


def test_replay_round_trip():
    products = f.build()
    receipt = json.loads(products["receipt.json"])
    assert set(receipt["outputs"]) == set(products)-{"receipt.json"}
    assert receipt["origins"]["Japan"] == [138.7488155,35.3406425]
    assert receipt["unique_weighted_training_arrays"] == {"pollena":82,"opening":92,"whole":86}
    for name,body in products.items():
        assert (f.HOME/"design"/name).read_bytes() == body
