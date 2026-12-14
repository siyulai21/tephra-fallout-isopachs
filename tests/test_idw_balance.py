"""Check the registered changes in target weighting without fitting another bed."""

from itertools import product
from xml.etree import ElementTree
from math import isclose
from statistics import mean
import numpy as np
import pytest

from benchmarks.wrapped_angular import idw_balance as b
from benchmarks.wrapped_angular import idw_balance_plot as plot


def test_figure_matches_every_primary_estimate(results):
    body = plot.drawing(results)
    assert body == (b.OUT / "influence.svg").read_bytes()
    svg = ElementTree.fromstring(body)
    dots = svg.findall(".//{*}circle")
    labels = [el.text for el in svg.findall(".//{*}text")]
    rows = [r for r in results["sensitivity.csv"] if (r["policy"], r["control"]) == ("fitted", "arithmetic")]
    assert len(rows) == len(dots) == 15
    for row in rows:
        assert plot.signed(row["delta"]) in labels
    assert sum(el.get("fill") == plot.RUST for el in dots) == 3


@pytest.fixture(scope="module")
def results():
    return b.build()


def test_archive_rebuild_including_empty_slots(results):
    for name, records in results.items():
        assert b.encode(records) == (b.OUT / name).read_bytes()
    slots = [r for r in results["slots.csv"] if r["edition"] == "historical"]
    assert len(slots) == 261
    assert sum(r["target_status"] == "absent" for r in slots) == 16
    assert sum(r["target_status"] == "no_measurement" for r in slots) == 4
    assert sum(r["target_status"] == "scored" for r in slots) == 241
    assert all(
        r["target_status"] == "absent"
        for r in slots
        if r["slug"] == "hudson-1991" and r["design"] == "quadrants"
    )
    assert {r["slug"] for r in slots if r["target_status"] == "no_measurement"} == {
        "b-tm",
        "campanian-ignimbrite",
        "mocho-huilo",
        "vesuvius-pollena-472",
    }
    assert len(results["cases.csv"]) == (29 + 28 + 29 + 9) * 6
    assert len(results["omissions.csv"]) == (24 + 23 + 24) * 6 * 5


def test_two_estimands_and_groups_are_distinct():
    block = [
        dict(slug="a", system="one", beds=1, region=-5, bed=-5),
        dict(slug="b", system="one", beds=1, region=-1, bed=-1),
        dict(slug="c", system="two", beds=10, region=2, bed=5),
    ]
    assert b.aggregate(block, "survey_region") == pytest.approx(-4 / 3)
    assert b.aggregate(block, "survey_bed") == pytest.approx(-1 / 3)
    assert b.aggregate(block, "system_region") == -0.5
    assert b.aggregate(block, "system_bed") == 1
    assert b.aggregate(block, "pooled") == pytest.approx(44 / 12)
    assert b.system("mount-st-helens-1980") == "mount-st-helens-1980"
    assert b.system("mocho-huilo") == b.system("mocho-enco")
    assert b.system("sakurajima-bunmei") == b.system("sakurajima-anei")
    with pytest.raises(ValueError):
        b.aggregate(block, "weighted_region")


def test_sharp_extrema_include_mixed_signs_with_common_ranking():
    block = [dict(region=-4, bed=3), dict(region=2, bed=-5), dict(region=1, bed=1)]
    all_values = [
        mean(r[key] for r, key in zip(block, keys, strict=True))
        for keys in product(("region", "bed"), repeat=len(block))
    ]
    assert b.bounds(block) == pytest.approx((min(all_values), max(all_values)))
    assert max(all_values) > 0 > max(all_values[0], all_values[-1])
    assert b.crossing(0.2, -0.8) == pytest.approx(0.2)
    assert b.crossing(-0.8, 0.2) == pytest.approx(0.8)
    assert b.crossing(b.TOL, -2) == 0
    assert b.crossing(1, b.TOL) == 1
    assert b.crossing(-1, -2) is None
    assert b.crossing(0, 0) == 0


def test_weights_are_assigned_to_every_bed_once_per_design(results):
    for counts in ([2, 2, 141], [1, 1, 1, 1], [4], [1, 7, 9]):
        w = np.concatenate([np.full(n, 1 / (n * len(counts))) for n in counts])
        ratio, concentration = b.concentration(counts)
        assert isclose(sum(w), 1)
        assert ratio == pytest.approx(w.max() / w.min())
        assert concentration == pytest.approx(1 / (w @ w))
    with pytest.raises(ValueError):
        b.concentration([2, 0, 5])
    for row in results["cases.csv"]:
        if row["largest"] == row["smallest"]:
            assert row["region"] == row["bed"]
            assert row["inv_weight_sq"] == pytest.approx(row["beds"])
        assert row["inv_weight_sq"] <= row["beds"] + 1e-9


def test_duplicate_missing_unpaired_and_inconsistent_rows_raise():
    _, tables = b.load("calbuco")
    raw = tables["pairs.csv.gz"]
    with pytest.raises(ValueError, match="duplicated"):
        b.losses(raw + [raw[-1]])
    with pytest.raises(ValueError, match="Missing"):
        b.losses(raw[1:])
    with pytest.raises(ValueError, match="finite"):
        b.losses([dict(raw[0], arithmetic_cm="nan")])
    with pytest.raises(ValueError, match="Unpaired"):
        b.losses([dict(raw[0], invalid="no prediction")])
    with pytest.raises(ValueError, match="Changed"):
        b.losses([dict(raw[0], bed_cm="17"), *raw[1:]])


def test_frozen_content_is_checked_before_use(tmp_path):
    path = tmp_path / "folds.csv"
    path.write_bytes(b"new edition\n")
    with pytest.raises(ValueError, match="Frozen input"):
        b.checked(path, "0" * 64)
    record, tables = b.load("calbuco")
    fold = tables["folds.csv"]
    with pytest.raises(ValueError, match="accounting"):
        b.slots("calbuco", record, fold[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        b.slots("calbuco", record, fold + fold[:1])
    _, rows = b.slots("calbuco", record, fold)
    tables["fold-scores.csv"][0]["bed_log_abs"] = "99"
    with pytest.raises(ValueError, match="differs"):
        b.audit_pairs(tables, rows)


def test_historical_quadrants_and_three_unpooled_editions(results):
    data = results["cases.csv"]
    rows = [
        r
        for r in data
        if r["policy"] == "fitted" and r["control"] == "arithmetic" and r["design"] == "quadrants"
    ]
    assert len(rows) == 31
    reversals = {r["slug"] for r in rows if r["edition"] == "historical" and r["reversal"]}
    assert reversals == {"askja-1875", "campanian-ignimbrite", "mocho-neltume", "sakurajima-anei", "ytt"}
    (calbuco,) = [r for r in rows if r["edition"] == "calbuco"]
    assert calbuco["weight_ratio"] == 70.5
    assert calbuco["region"] == pytest.approx(-0.9879944564)
    assert calbuco["bed"] == pytest.approx(3.1771243605)
    helens = [r for r in rows if r["slug"] == "mount-st-helens-1980"]
    assert len(helens) == 2 and abs(helens[0]["bed"] - helens[1]["bed"]) > 0.1
    assert all(r["maximum"] < 0 for r in results["sensitivity.csv"] if r["design"] != "quadrants")
    for r in results["mixtures.csv"]:
        assert (r["surveys"], r["systems"], r["beds"]) == {
            "geographic": (29, 24, 2622),
            "quadrants": (28, 23, 2500),
            "distal": (29, 24, 696),
        }[r["design"]]


def test_recompute_historical_comparison_directly_from_rows(results):
    # Independent aggregation with arrays, without the case or fold summary files.
    import pandas as pd

    frame = pd.read_csv(b.BASE / "pairs.csv.gz")
    frame = frame.query("policy == 'fitted' and design == 'quadrants'").copy()
    frame["diff"] = np.abs(np.log(frame.bed_cm / frame.measured_cm)) - np.abs(
        np.log(frame.arithmetic_cm / frame.measured_cm)
    )
    frame["group"] = frame.slug.str.replace(r"^(mocho|sakurajima)-.*", r"\1", regex=True)
    regions = (
        frame.groupby(["group", "slug", "fold"]).mean(numeric_only=True)["diff"].groupby(level=[0, 1]).mean()
    )
    beds = frame.groupby(["group", "slug"])["diff"].mean()
    summary = {
        r["rule"]: r
        for r in results["sensitivity.csv"]
        if (r["design"], r["policy"], r["control"]) == ("quadrants", "fitted", "arithmetic")
    }
    for name, control in {
        "survey_region": regions.mean(),
        "survey_bed": beds.mean(),
        "system_region": regions.groupby(level=0).mean().mean(),
        "system_bed": beds.groupby(level=0).mean().mean(),
        "pooled": frame["diff"].mean(),
    }.items():
        assert summary[name]["delta"] == pytest.approx(control, abs=1e-11)
    assert regions.mean() < 0 < beds.mean()
    assert summary["survey_bed"]["sign_changes"] == 6
    assert summary["survey_region"]["maximum"] < 0
    assert summary["survey_bed"]["omit_for_min"] == "cordon-caulle-2011"
