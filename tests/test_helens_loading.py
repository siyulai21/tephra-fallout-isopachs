"""Reproduce the unit and rounding audit without altering the fitting survey."""
from collections import Counter
from fractions import Fraction as Q
import json

import pytest

from benchmarks import helens_loading as loading
from benchmarks.european_airfall import read_csv


def test_recompute_loading_diagnostics():
    products = loading.build()
    for name, data in products.items():
        assert (loading.AUDIT / name).read_bytes() == data
    receipt = json.loads(products["provenance.json"])
    assert receipt["if_commission_values_share_a_target_kg"] == 630_000_000_000
    sites = read_csv(loading.AUDIT / "sites.csv")
    assert len({s["id"] for s in sites}) == len(sites) == 235
    assert Counter(s["status"] for s in sites) == receipt["counts"] == {
        "unverified_control": 48, "no_thickness": 2, "transect_zero": 5,
        "no_density": 11, "tested": 169,
    }
    for site in sites:
        if site["status"] != "tested":
            assert site["loads_lo"] == site["loads_hi"] == ""
            continue
        assert Q(site["exact_mm_lo"]) <= Q(site["exact_mm_hi"])
        assert Q(site["loads_lo"]) <= Q(site["exact_mm_lo"])
        assert Q(site["loads_hi"]) >= Q(site["exact_mm_hi"])
    tb = [s for s in sites if s["group"] == "TB"]
    assert len(tb) == 33
    assert sum(s["fits_nominal"] == "False" for s in tb) == 6
    assert sum(s["fits_missoula"] == "False" for s in tb) == 10
    assert sum(s["fits_missoula_rounded"] == "False" for s in tb) == 10


def test_rounding_envelopes_and_impossible_common_weight():
    # Closest ties are accepted. A zero load can represent a small positive amount.
    assert loading.conversion(Q(".05"), Q(0), Q(0), Q(".1"), "rounded_loads") == (
        0, Q(1, 9), Q(".05"), Q(".15"))
    assert loading.conversion(Q(1), Q(".5"), Q(".1"), Q(".1"), "printed_mm") == (
        1, 1, Q(".05"), Q(".15"))
    # The reported thickness is unused when both load columns are rounded.
    mode = "rounded_loads"
    lo8, hi8, d8, cap8 = loading.conversion(Q(0), Q("1.8"), Q(".4"), Q(".1"), mode)
    lo12, hi12, d12, cap12 = loading.conversion(Q(0), Q("1"), Q(".1"), Q(".1"), mode)
    assert d8 == Q(".35") * Q(".45") / Q("1.85")
    assert cap12 == Q(".15") * Q(".45") / Q(".95")
    assert d12 < cap12 < d8 < cap8
    pair = [("TB8", lo8, hi8, d8, cap8, Q(".4")), ("TB12", lo12, hi12, d12, cap12, Q(".1"))]
    result = loading.summary(("TB", Q(".1")), mode, pair)
    assert not result["common_possible"]
    assert result["necessary_halfwidth_kg_m2"] == "0.06964286"
    with pytest.raises(ValueError):
        loading.conversion(Q(1), Q(1), Q(1), Q(1), "unknown")


def test_group_compatibility_is_a_conditional_claim():
    rows = read_csv(loading.AUDIT / "coefficients.csv")
    assert len(rows) == 40
    for mode in ["printed_mm", "rounded_loads"]:
        run = [r for r in rows if r["mode"] == mode]
        assert sum(int(r["count"]) for r in run) == 169
        incompatible = {r["group"] for r in run if r["common_possible"] == "False"}
        assert incompatible == ({"JD", "DZ20", "DZ21", "TB"} | ({"SW"} if mode == "printed_mm" else set()))
        assert {r["row_conflicts"] for r in run} == {"0"}
    tb = {r["mode"]: r for r in rows if r["group"] == "TB"}
    assert tb["rounded_loads"]["lower_site"] == "MSH-TB8"
    assert tb["rounded_loads"]["upper_site"] == "MSH-TB12"
    assert tb["truncate_variable"]["common_possible"] == "False"
    assert tb["loose_variable"]["common_possible"] == "True"
    assert Q(tb["loose_variable"]["smallest_upper"]) < Q(".1")


def test_montana_order_challenges_distinguish_butte_from_the_traverse():
    from benchmarks import helens_montana as montana

    for name, data in montana.build().items():
        assert (loading.AUDIT / name).read_bytes() == data
    info = json.loads((loading.AUDIT / "montana.json").read_text())
    assert 120_000 < info["distance_from_TBUNKNOWN_m"] < 121_000
    assert info["closest_numbered"] == "MSH-TB34"
    assert info["butte_to_TBUNKNOWN_m"] < 1300
    assert info["missoula_to_TB1_m"] < 1000
    rows = read_csv(loading.AUDIT / "montana-order.csv")
    assert Counter(r["figure"] for r in rows) == {"1": 33, "2": 33, "336": 33, "338": 528}
    for fig in ("1", "2", "336", "338"):
        group = [r for r in rows if r["figure"] == fig]
        assert len({r["omitted"] for r in group}) == len(group)
        assert float(group[0]["rms_km"]) < 3.2
        assert all(float(r["rms_km"]) > 20 for r in group if "TBUNKNOWN" not in r["omitted"])
        assert abs(float(group[0]["km_per_pixel"])/float(group[0]["bar_km_per_pixel"]) - 1) < .03
    alternatives = [r["omitted"].split() for r in rows if r["figure"] == "338"][:3]
    assert {pair[1] for pair in alternatives} == {"MSH-TB32", "MSH-TB33", "MSH-TB34"}
    links = read_csv(loading.AUDIT / "station-links.csv")
    assert Counter(r["passes"] for r in links) == {"32": 26, "31": 1, "30": 1, "12": 1, "0": 3}
    path = loading.AUDIT.parents[3] / "inputs/mount-st-helens-1980-phases.csv"
    survey = {b["SectionID"]: b for b in read_csv(path)}
    for link in links:
        bed = survey[link["section"]]
        assert Q(bed["Thickness"]) * 10 == Q(link["mm"])
        if link["section"] == "MSH-TB1":
            assert "three-reading mean" in bed["Reference"]
        else:
            assert ("mass-derived initial" in bed["Reference"]) == (link["passes"] == "32")
