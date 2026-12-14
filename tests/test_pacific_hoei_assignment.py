from collections import Counter
from itertools import combinations
from math import fsum

from pyproj import Geod

from benchmarks import pacific_hoei_assignment as study
from benchmarks.european_airfall import read_csv


def test_all_assignments_and_partial_matches_replay():
    for name, data in study.build().items():
        assert (study.OUT/name).read_bytes() == data
    rows = read_csv(study.OUT/"assignments.csv")
    assert len(rows) == 2720
    assert Counter(r["code"].count("-") for r in rows) == {3: 20, 2: 300, 1: 1200, 0: 1200}
    for r in rows:
        labels = [v for v in r["code"].split("/") if v != "-"]
        assert len(labels) == len(set(labels))
        for metric in study.METRICS:
            assert bool(r[metric]) == bool(r["rank_"+metric])
            assert bool(r[metric]) == (len(labels) >= (2 if metric == "shape_cm" else 1))


def test_direct_distances_and_competing_assignments():
    rows = read_csv(study.OUT/"assignments.csv")
    main = [r for r in rows if r["source"] == "exclude_2500" and r["destination"] == "GSI"
            and "-" not in r["code"]]
    assert len(main) == 60
    g = Geod(ellps="WGS84")
    xy = {(r["frame"], r["label"]): (float(r["longitude"]), float(r["latitude"]))
          for r in read_csv(study.OUT/"positions.csv")}

    def cm(x, y):
        return round(100*g.inv(*x, *y)[2])

    for r in main:
        stations = [xy["exclude_2500", k] for k in ["B060", "B065", "B067"]]
        sites = [xy["GSI", k] for k in r["code"].split("/")]
        d = [cm(x, y) for x, y in zip(stations, sites, strict=True)]
        assert int(r["squared_cm2"]) == fsum(q*q for q in d)
        assert int(r["absolute_cm"]) == sum(d)
        assert int(r["maximum_cm"]) == max(d)
        assert int(r["shape_cm"]) == sum(abs(cm(stations[i], stations[j])-cm(sites[i], sites[j]))
                                         for i, j in combinations(range(3), 2))
    prior = next(r for r in main if r["proposed"] == "True")
    assert prior["code"] == "MK4/MK5/MK2"
    assert [prior["rank_"+m] for m in study.METRICS] == ["7", "7", "13", "11"]
    for m in ["squared_cm2", "absolute_cm"]:
        assert [r["code"] for r in main if r["rank_"+m] == "1"] == ["MK4/MK5/MK1"]
    assert {r["code"] for r in main if r["rank_maximum_cm"] == "1"} == {"MK4/MK5/MK1", "MK4/MK5/MK3"}


def test_forbidden_destinations_costs_and_fixed_endpoints():
    omissions = read_csv(study.OUT/"forbidden.csv")
    assert len(omissions) == 2500
    for r in omissions:
        assert int(r["penalty"]) == int(r["restricted_cost"])-int(r["best"]) >= 0
        assert r["forbidden"] not in r["winners"]
        assert int(r["remaining"]) == {0: 4, 1: 12, 2: 24}[r["subset"].count("+")]
    fixed = read_csv(study.OUT/"fixed-endpoints.csv")
    assert len(fixed) == 60
    for m in ["squared_cm2", "absolute_cm"]:
        assert Counter(r["code"] for r in fixed if r["conditional_rank_"+m] == "1") == {"MK4/MK5/MK2": 20}
    assert {r["code"] for r in fixed if r["conditional_rank_shape_cm"] == "1"} == {
        "MK4/MK1/MK2", "MK4/MK3/MK2"}


def test_unresolved_and_ties_do_not_choose_labels_by_order():
    rows = [{"code": key, "cost": score} for key, score in (("b", 3), ("c", 4), ("a", 3))]
    assert study.ranks(rows, "cost") == {"a": 1, "b": 1, "c": 3}
    empty = study.fit_assignment({}, {}, (), ())
    assert empty["code"] == "-/-/-" and empty["proposed"] == ""
    assert not any(empty[m] for m in study.METRICS)
