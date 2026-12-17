"""Reproduce the Mazama section checks and challenge their interpretation."""
from collections import Counter
from fractions import Fraction
from statistics import median

import pytest

from benchmarks import mazama_window as mw


def table(name):
    return mw.inventory.rows(mw.STUDY / (name + ".csv"))


def test_replay(tmp_path):
    mw.run()
    mw.run(tmp_path)
    assert sorted(f.name for f in tmp_path.glob("*.csv")) == sorted(
        f.name for f in mw.STUDY.glob("*.csv"))
    for f in tmp_path.glob("*.csv"):
        assert f.read_bytes() == (mw.STUDY / f.name).read_bytes()


def test_sections_and_disjoint_beds():
    records = table("sections")
    assert len(records) == len({r["section"] for r in records}) == 138
    assert sum(r["direct"] == "lower_limit" for r in records) == 106
    assert sum(r["pumices"] in mw.JOINED for r in records) == 6
    indexed = {r["section"][-3:]: r for r in records}
    assert indexed["001"]["pumices_cm"] == "162"
    assert indexed["001"]["four_beds_cm"] == "163.75"
    assert indexed["086"]["pumices_cm"] == "1200"
    assert indexed["086"]["extra_ge_25pct"] == ""
    assert indexed["136"]["pumices_cm"] == "60"
    assert indexed["047"]["four_beds"] == "unavailable"
    assert indexed["107"]["pumices_cm"] == "745"
    assert all(indexed["107"][f"extra_ge_{n}pct"] == "unknown" for n in mw.LEVELS)
    with pytest.raises(ValueError, match="joined"):
        mw.combine(("", "J 100", "", "J 110"))


@pytest.mark.parametrize("token", ["0", "", "T", "< 2", "J 10", "J 10 +"])
def test_never_impute(token):
    assert mw.subtotal((token, "1")) == ("unavailable", "")
    assert mw.increase(("1", token), 10) == ""
    assert mw.increase((token, "1"), 10) == ""


def test_threshold_can_be_unidentified_even_for_an_exact_numerator():
    assert mw.increase(("0.5", "2"), 25) == "yes"
    assert mw.increase(("0.5", "2 +"), 25) == "unknown"
    assert mw.increase(("0.5", "2 +"), 50) == "no"
    assert mw.increase(("0.5 +", "2"), 25) == "yes"
    assert mw.increase(("0.5 +", "2"), 50) == "unknown"
    assert mw.increase(("245 +", "500 +"), 50) == "unknown"
    assert mw.increase(("245", "3000"), 10) == "no"
    assert mw.increase(("300", "500"), 50) == "yes"


def test_common_subset():
    walls = table("same-walls")
    assert len(walls) == 17
    assert median(float(r["lower_cm"]) for r in walls) == 16
    assert median(float(r["ashes_cm"]) for r in walls) == 1.75
    assert median(float(r["all_three_cm"]) for r in walls) == 18
    assert all(float(r["all_three_pct"]) > float(r["lower_pct"]) for r in walls)
    assert sum(float(r["all_three_pct"]) >= 25 for r in walls) == 4


def test_sector_edges_and_links():
    assert list(map(mw.classify, (-22.5, 67.499, 67.5, 157.5, 337.5))) == [
        "NNE", "NNE", "ESE", "other", "NNE"]
    assert mw.boundary_km(67.5, 50) == 0
    assert mw.boundary_km(247.5, 50) == pytest.approx(50)
    sites = table("directions")
    assert Counter(r["status"] for r in sites) == {"plain": 78, "minimum": 19}
    assert all(r["baseline"] == r["anchor"] for r in sites)
    assert all((r["interior"] == "edge") == (float(r["boundary_km"]) <= float(r["shift_km"]))
               for r in sites)
    assert sum(r["interior"] == "edge" for r in sites) == 11
    assert not {r["section"] for r in table("links")} & {r["section"] for r in sites}
    mb = [r for r in table("links") if r["linked"] == "B2020-046"]
    assert min(mb, key=lambda r: float(r["registered_km"]))["section"] == "Y1990-A103"
    assert min(mb, key=lambda r: float(r["anchor_km"]))["section"] == "Y1990-A128"


def test_matches_keep_reuse_and_exception():
    matches = table("matches")
    assert len(matches) == 72
    close = [r for r in matches if int(r["within_10pct"])]
    assert len({tuple(sorted((r["query"], r["partner"]))) for r in close}) == 41
    for side, n, partners in (("ESE", 20, 18), ("NNE", 36, 16)):
        rows = [r for r in close if r["query_group"] == side]
        assert (len(rows), len({r["partner"] for r in rows})) == (n, partners)
    assert [(r["query"], r["partner"]) for r in close if float(r["ese_minus_nne_pp"]) <= 0
            ] == [("Y1990-A065", "Y1990-A024")]


def test_grain_shares_are_not_bulk_shares():
    for h, q, y in [(0, .4, 1), (.25, .4, .5), (.21, .35, 2), (.4, .4, 2)]:
        f = mw.bulk_fraction(h, q, y)
        assert y*f*q/(y*f+(1-f)) == pytest.approx(h)
    assert mw.bulk_fraction(Fraction(1, 4), Fraction(2, 5), 1) == Fraction(5, 8)
    for args in ((.5, .4, 1), (0, 0, 1), (.25, .4, 0)):
        with pytest.raises(ValueError):
            mw.bulk_fraction(*args)
