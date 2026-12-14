"""No-fit controls for distal membership, archived scores and typed ledgers."""

import gzip
from math import log

import pytest

from benchmarks.wrapped_angular.calibration_distal import endpoint
from benchmarks.wrapped_angular.calibration_distal_checks import check_site, verify_deletions
from benchmarks.wrapped_angular.calibration_distal_inputs import (
    checked, geography, infer, report_values, scheduled, support,
)
from benchmarks.wrapped_angular.calibration_distal_report import (
    compress, encode, read_inputs,
)
from benchmarks.wrapped_angular.calibration_distal_weights import primary


def test_report_semantics_and_training_mask_identity():
    source = {2: dict(Thickness="20"), 3: dict(Thickness="3"), 4: dict(Limit_cm=".005"),
              5: dict(Lower_cm="1", Upper_cm="1.1")}
    kinds = {2: ("point", False), 3: ("point", True), 4: ("upper", False), 5: ("interval", False)}
    reports = report_values(source, kinds)
    assert [r["kind"] for r in reports.values()] == ["measurement", "minimum", "upper", "interval"]
    test = dict(bed_median_cm="1.03", log_score=str(log(.1)), cdf=".4", kind="interval")
    values = infer(reports[5], test, "interval")
    assert values["cdf_lower"] == .4 and values["cdf_upper"] == pytest.approx(.5)
    assert values["log_ratio_at_report"] is None
    with pytest.raises(ValueError, match="class"):
        infer(reports[3], test, "point")
    # Row 4 is masked, so an inferred complement would differ.
    fold = dict(train=[2, 3], test=[5], fit=dict(training_rows=[3, 2]))
    assert scheduled(fold, kinds) == ([2, 3], [5])
    fold["fit"]["training_rows"].append(4)
    with pytest.raises(ValueError, match="identities"):
        scheduled(fold, kinds)
    with pytest.raises(ValueError, match="Duplicate"):
        checked(lambda r: r["kind"], [test, test])
    source[5]["Upper_cm"] = ".99"
    with pytest.raises(ValueError, match="range"):
        report_values(source, kinds)


def test_ellipsoid_bearing_undefined_at_vent_and_antipode():
    sites = {2: dict(Lon=0., Lat=0.), 3: dict(Lon=180., Lat=0.), 4: dict(Lon=1., Lat=0.)}
    distances = geography((0., 0.), sites, sites)
    assert distances[2] == (0., None)
    assert distances[3][1] is None
    assert distances[4] == pytest.approx((111.319490793, 90.))
    training = [(120., 90., False), (60., 135., True), (1., 89., True)]
    assert support(training, 190., 89., 120.) == dict(
        angular_support=1, measured_support=0, closest_deg=1., nearest_measured_deg=46.,
    )


def test_canonical_round_trip_and_rejected_change():
    base = dict(eruption="a", named="a", broad="a", row_id=2, fold=0)
    row = dict(**base, kind="measurement", report_cm=.03, bed_median_cm=.04, log_score=-2.,
               upper_cm=None, radius_km=10., max_train_km=9., bearing_deg=20., radial="near",
               **support([(9., 10., True)], 10., 20., 9.),
               **endpoint("measurement", .9750000000000001, -2., .04, .03))
    raw = encode([row])
    assert gzip.decompress(compress(raw)) == raw
    assert read_inputs(raw) == [row]
    check_site(row, {"a": "a"}, {"a": "a"})
    with pytest.raises(ValueError, match="Changed cdf_upper"):
        check_site({**row, "cdf_upper": .99}, {"a": "a"}, {"a": "a"})
    with pytest.raises(ValueError, match="record layout"):
        encode([row, base])
    fold = dict(eruption="a", fold=0, max_train_km=8., train=7, test=3)
    extra = dict(beyond=2, beyond_measured=1, status="passed", fold_passed="True", fit_passed="False")
    assert read_inputs(encode([{**fold, **extra}]), folds=True) == [fold]


def test_second_aggregation_detects_disagreement():
    named = {"a": "A", "a2": "A", "b": "B", "c": "C"}
    cells = [("a", 0, .99), ("a", 0, .98), ("a", 1, .4), ("a2", 1, .01), ("b", 0, .02), ("c", 2, .5)]
    sites = [dict(eruption=s, named=named[s], broad=named[s], fold=k, kind="measurement", radial="far",
                  **endpoint("measurement", q, 2., .05, .01)) for s, k, q in cells]
    original = [dict(eruption=s, fold=str(k), above_upper=int(q > .975), below_lower=int(q < .025))
                for s, k, q in cells]
    tables = primary(sites)
    verify_deletions(tables, original, named)
    original[0]["above_upper"] = 0
    with pytest.raises(ValueError, match="disagrees"):
        verify_deletions(tables, original, named)
