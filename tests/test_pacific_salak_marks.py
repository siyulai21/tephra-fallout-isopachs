"""Preserve both Salak readings and test horizontal agreement without joining attributes."""
from collections import Counter
import csv
from io import StringIO
from itertools import permutations

import numpy as np
import pytest

from benchmarks import pacific_salak_marks as survey


@pytest.fixture(scope="module")
def files():
    data = survey.output()
    survey.reg.save(survey.OUT,data,True)
    return {k[:-4]:list(csv.DictReader(StringIO(b.decode()))) for k,b in data.items() if k.endswith(".csv")}


def test_each_reader_supplies_each_candidate_once(files):
    items = files["localities"]
    for p,n,n_location,largest in (("a",108,107,1.415),("b",48,47,2.237)):
        readings = [r for r in items if r["panel"]==p]
        assert [z["candidate"] for z in readings]==[f"{p.upper()}{i:03d}" for i in range(1,n+1)]
        assert sorted(int(z["review_row"]) for z in readings)==list(range(1,n+1))
        distances = [float(z["pick_difference_px"]) for z in readings if z["pick_difference_px"]]
        assert len(distances)==n_location and max(distances)<largest
        assert all(z["unit"]=="cm" for z in readings)
    revised = [(r["candidate"],r["first"],r["review"]) for r in items if r["first"]!=r["review"]]
    assert revised==[("B020","0.7","?"),("B026","1","0.7")]
    assert set(survey.RULES) <= {r["candidate"] for r in items}


def test_distinct_quantities_limits_and_inscriptions(files):
    records = {z["candidate"]:z for z in files["localities"]}
    assert Counter(z["decision"] for z in records.values())==dict(
        measurement=69,upper_limit=4,lower_limit=29,historical=2,occurrence=2,
        printed_zero=1,unplaced=3,lithic=46)
    assert records["A026"]["magnitude"]=="0" and not records["A026"]["relation"]
    assert records["A045"]["inscription"]==">230" and records["A046"]["inscription"]=="300"
    assert records["A045"]["decision"]=="lower_limit" and records["A046"]["decision"]=="unplaced"
    assert survey.point(records["A045"])==survey.point(records["A046"])
    assert records["A061"]["magnitude"]==records["A062"]["magnitude"]=="500"
    assert survey.point(records["A061"])!=survey.point(records["A062"])
    lithics = [r for r in records.values() if r["panel"]=="b"]
    assert all(z["quantity"]=="maximum lithic" for z in lithics)
    assert [z["inscription"] for z in lithics].count("<1")==5
    assert [z["inscription"] for z in lithics].count(">1")==1
    assert all(z["decision"] in {"unplaced","lithic"} for z in lithics)
    for label in ("", "25.5", "≥25", "0.0", "<0", "<-10", "4?", "500 cm"):
        with pytest.raises(ValueError,match="Unexpected thickness label"):
            survey.classify("A002",label)


def test_assignment_prefers_count_then_distance_and_allows_missing():
    d = np.array([[2,6,700],[5,70,799],[12,13,900]],dtype=np.int64)
    assert survey.assignment(d,.006)=={0:1,1:0}
    assert survey.assignment(d,.001)=={}
    # Check cardinality then distance by direct enumeration, allowing dummy columns.
    for k in (2,5,6,13,70,899,900):
        def cost(perm):
            real = [d[i,j] for i,j in enumerate(perm) if j<3 and d[i,j]<=k]
            return -len(real),sum(real)
        p = survey.assignment(d,k/1000.)
        assert (-len(p),sum(d[i,j] for i,j in p.items()))==min(map(cost,permutations(range(6),3)))
        assert len(set(p.values()))==len(p)


def test_horizontal_tests_are_distinct_and_insensitive_to_block(files):
    index = {(z["subset"],z["method"],int(z["threshold_m"])):z for z in files["alignment"]}
    for subset,na,nb in (("all-anchors",108,48),("placed",105,46),("solid",105,45)):
        for method in ["all-ticks","graticule","terrain","west","central","east","north","middle","south"]:
            s = index[subset,method,75]
            assert int(s["n_a"])==na and int(s["n_b"])==nb
            distinct = 0 if method in {"all-ticks","graticule"} else 32
            assert int(s["distinct_count"])==distinct
            for radius in (75,150):
                m = [z for z in files["matches"] if z["subset"]==subset and z["method"]==method
                     and int(z["threshold_m"])==radius]
                assert len(m)==nb
                chosen = [z["paired_to"] for z in m if z["paired_to"]]
                meta = index[subset,method,radius]
                assert len(chosen)==len(set(chosen))==int(meta["distinct_count"])<=int(meta["nearest_count"])
                assert all(float(z["paired_m"])<=radius for z in m if z["paired_to"])
    assert index["all-anchors","terrain",150]["nearest_count"]=="33"
    assert index["all-anchors","terrain",150]["distinct_count"]=="32"
    assert index["placed","terrain",150]["nearest_count"]=="32"
    assert index["placed","terrain",150]["distinct_count"]=="32"
    assert index["placed","terrain",75]["median_nearest_m"]=="31.22"


def test_no_transfer_of_soil_coordinates_and_release_bounds(files):
    points = {z["candidate"]:z for z in files["positions"]}
    assert set(points)=={z["candidate"] for z in files["localities"]}
    assert {k for k,z in points.items() if z["role"]=="annotation anchor"}=={"A046","B017","B020"}
    assert {k for k,z in points.items() if z["inside_release_bounds"]=="False"}=={"A001"}
    assert {k for k,z in points.items() if z["outside_window_centers"]=="True"}=={
        "A001","A055","A108","B011","B028"}
    placed = {(z["sample"],z["panel"]):z for z in files["soils"] if z["method"]=="terrain"}
    for panel,key,target in (("a","A082",34.02),("b","B043",19.09)):
        row = placed["SK12-43",panel]
        assert row["nearest"]==key and float(row["distance_m"])==target
        assert float(row["latitude"])!=float(points[key]["latitude"])
        assert float(row["longitude"])!=float(points[key]["longitude"])
        assert float(placed["SK11-108",panel]["distance_m"])>550.
        assert placed["SK11-107",panel]["latitude"]==placed["SK11-108",panel]["latitude"]
        assert placed["SK11-107",panel]["longitude"]==placed["SK11-108",panel]["longitude"]


def test_ink_check_and_doublet_cross_panel_support(files):
    shapes = {z["members"]:(int(z["pixels"]),int(z["width"]),int(z["height"])) for z in files["ink"]}
    assert shapes["A045 A046"]==(108,12,11)
    assert shapes["A061 A062"]==(137,11,14)
    assert shapes["B035 B036"]==(115,11,14)
    pairs = {z["candidate"]:z for z in files["matches"] if z["subset"]=="placed"
             and z["method"]=="terrain" and z["threshold_m"]=="75"}
    for b,a,d in (("B035","A061",9.148),("B036","A062",19.803)):
        assert pairs[b]["paired_to"]==pairs[b]["closest"]==a
        assert float(pairs[b]["nearest_m"])==d and float(pairs[b]["second_m"])>100.


def test_all_screened_peaks_are_accounted_for_and_pale_mark_retained(files):
    found = {k for z in files["screen"] for k in z["within_7_px"].split()}
    expected = {r["candidate"] for r in files["localities"]}
    assert expected-found=={"B038"} and not found-expected
    for panel,n,peaks in [("a",121,102),("b",61,42)]:
        entries = [z for z in files["screen"] if z["panel"]==panel]
        assert len(entries)==n and sum(bool(z["within_7_px"]) for z in entries)==peaks
        assert {z["interpretation"] for z in entries if not z["within_7_px"]}<={
            "panel letter","Cibeureum colour","Kawah Ratu colour"}
