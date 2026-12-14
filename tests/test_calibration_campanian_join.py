"""Controls for the post-registration Campanian crosswalk and sensitivity."""
from csv import DictReader
from itertools import product
from math import log

import pytest

from benchmarks.wrapped_angular import calibration_campanian_join as study


def forecast(index=2, **fields):
    data = dict(row_id=str(index), fold="0", kind="measurement", radial="near", radius_km="126",
                max_train_km="110", report_cm="2", bed_median_cm="4",
                log_ratio_at_report=str(log(2.)), cdf=".99", cdf_lower=".99", cdf_upper=".99")
    return {**data, **fields}


def point(code="A", **changes):
    data = dict(EvidenceID=code, Kind="measurement", Reported_lower_limit_cm="", Thickness="2")
    return {**data, **changes}


def record(code="A", **changes):
    data = dict(evidence_id=code, aliases="", trace="named", setting="land", quantity="bed",
                review_group="inherited", doi_cluster="A", site_bed=1)
    return {**data, **changes}


def qcdf(value):
    return dict(cdf=value, cdf_lower=value, cdf_upper=value)


@pytest.mark.parametrize("q, expected", [
    (0, (0, 1, 0)), (.025, (0, 0, 1)), (.975, (0, 0, 1)),
    (.9750000001, (1, 0, 1)), (1, (1, 0, 0)),
])
def test_threshold_ties(q, expected):
    sample = study.observation(point(), forecast(**qcdf(q)))
    assert (sample["high"], sample["low"], sample["ambiguous"]) == expected


@pytest.mark.parametrize("radius, label, distal", [
    (0, "inner", 0), (80, "inner", 0), (100, "rim", 0), (125, "near", 1), (125.00001, "far", 1),
])
def test_radial_boundary(radius, label, distal):
    pred = forecast(radius_km=radius, radial=label, max_train_km=100)
    assert study.observation(point(), pred)["distal"] == distal


@pytest.mark.parametrize("changes", [
    dict(kind="minimum"), dict(cdf_lower=0.), dict(report_cm="2.01"),
    dict(bed_median_cm="nan"), dict(log_ratio_at_report="1"), dict(radial="inner"),
    dict(row_id=3), qcdf(1.01),
])
def test_inconsistent_forecast(changes):
    with pytest.raises(ValueError):
        study.crosswalk([record()], [point()], {2: forecast(**changes)})


def test_type_alias_or_coverage_failure():
    for data in ([point("B")], [point(Reported_lower_limit_cm="true")],
                 [point(Kind="upper_limit")], [point(Kind="interval")]):
        with pytest.raises(ValueError):
            study.crosswalk([record()], data, {2: forecast()})
    with pytest.raises(ValueError, match="alias"):
        study.crosswalk([record(aliases="A")], [point()], {2: forecast()})
    with pytest.raises(ValueError, match="Repeated"):
        study.crosswalk([record(), record()], [point()], {2: forecast()})
    with pytest.raises(ValueError, match="Unmatched"):
        study.crosswalk([record()], [point()], {})


def test_context_controls_and_empty_results():
    records = [record(), record("B", setting="unknown", quantity="unspecified", site_bed=0, trace="compiler"),
               record("C", doi_cluster="C")]
    observations = [point(i) for i in "ABC"]
    forecasts = {2: forecast(), 3: forecast(3, **qcdf(0.), bed_median_cm=1., log_ratio_at_report=-log(2.)),
                 4: forecast(4, radius_km=1., radial="inner", **qcdf(.5))}
    rows = study.crosswalk(records, observations, forecasts)
    cells = study.tabulate(rows)
    case = next(c for c in cells if c["partition"] == "total" and c["distal"])
    assert (case["source_count"], case["count"], case["high"], case["low"]) == (3, 2, 1, 1)
    assert case["fraction"] == case["mean_log_ratio"] == 0.
    assert case["clusters"] == 1
    assert all(c["source_count"] == 0 for c in cells
               if c["partition"] == "site_bed_setting" and c["group"] == "unknown")
    deletions = study.omissions(rows)
    assert len(deletions) == 6
    assert [d["removed"] for d in deletions] == [2, 0, 1, 0, 1, 0]
    for row in deletions:
        if row["omit"] == "A":
            assert row["count"] == row["clusters"] == 0
            assert row["mean_log_ratio"] is row["fraction"] is None
        elif row["category"] != "all":
            assert row["fraction"] == 1. and row["mean_log_ratio"] == log(2.)


def test_recount_can_detect_a_swapped_tail():
    records = [record(str(i)) for i in range(142)]
    observations = [point(str(i)) for i in range(142)]
    forecasts = {i+2: forecast(i+2, **qcdf(1. if i < 20 else .5),
                               radius_km=126 if i < 21 else 1., radial="near" if i < 21 else "inner")
                 for i in range(142)}
    rows = study.crosswalk(records, observations, forecasts)
    cells = study.tabulate(rows)
    study.independently_check(rows, observations, forecasts, cells)
    cells[0]["high"] -= 1
    with pytest.raises(ValueError, match="subgroup counts"):
        study.independently_check(rows, observations, forecasts, cells)
    rows[0]["high"] = 0
    with pytest.raises(ValueError, match="decision"):
        study.independently_check(rows, observations, forecasts, cells)


def test_complete_partition_including_unoccupied_cells():
    """Check keys explicitly. A missing zero in a Counter can equal an explicit zero."""
    with study.LEDGER.open(encoding="utf-8") as f:
        records = list(DictReader(f))
    classes = {k: {r[k] for r in records} for k in study.PARTITIONS}
    classes.update(total={"all"}, named_subset={"site-bed", "other"}, site_bed_setting=classes["setting"])
    expected = {(k, g, t) for k, values in classes.items() for g, t in product(values, ("0", "1"))}
    with study.LEDGER.with_name("groups.csv").open(encoding="utf-8") as f:
        cells = list(DictReader(f))
    received = {(r["partition"], r["group"], r["distal"]) for r in cells}
    assert received == expected and len(cells) == len(expected) == 84
    for row in cells:
        if row["count"] == "0":
            assert row["mean_log_ratio"] == row["fraction"] == ""
            assert all(row[k] == "0" for k in ("high", "low", "covered", "folds", "clusters"))
