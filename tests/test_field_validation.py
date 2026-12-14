"""Holdout scoring must use source evidence without changing fitted events."""
import csv
import math

import pytest

from benchmarks.wrapped_angular.field_validation import REPORT, ROOT, holdout_summary, input_kinds, render
from benchmarks.wrapped_angular.catalogue import SUMMARY


def test_source_minimum_uses_survival_probability_not_point_density():
    kinds = input_kinds(b"Kind,Thickness,Reported_lower_limit_cm,Pseudo\n"
                        b"measurement,40,40,\nmeasurement,50,,\nmeasurement,0,,yes\n"
                        b"upper_limit,,,\ninterval,,,\n")
    assert kinds == {2: ("point", True), 3: ("point", False), 5: ("upper", False), 6: ("interval", False)}
    rows = [dict(design="geographic", fold=fold, row_id=row_id, kind=kinds[row_id][0], cdf=cdf, log_score=score)
            for fold, row_id, cdf, score in [(0, 2, .01, -10), (0, 3, .5, -2),
                                           (0, 5, .1, -6), (0, 6, .5, -4), (1, 2, 1, -20)]]
    total, first, second = holdout_summary(kinds, rows)
    assert first["minimum_negative_log_score"] == pytest.approx(-math.log(.99))
    assert first["held_out"] == 4 and first["minima"] == first["measured"] == 1
    assert first["measured_negative_log_score"] == 2 and first["measured_coverage95"] == 1
    assert second["measured_coverage95"] is None and second["minimum_cdf_at_one"] == 1
    assert total["minimum_negative_log_score"] == math.inf
    assert total["measured_coverage95"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        list(holdout_summary(kinds, rows + rows))
    with pytest.raises(ValueError, match="reported minimum"):
        input_kinds(b"Kind,Thickness,Reported_lower_limit_cm\nmeasurement,20,40\n")


def test_published_field_validation_replays_archived_predictions():
    assert (ROOT / REPORT).read_text(encoding="utf-8") == render(ROOT)


def test_catalogue_uses_geographic_field_qualifiers_only():
    with (ROOT / REPORT).open(encoding="utf-8") as handle:
        field = {r["eruption"]: r for r in csv.DictReader(handle)
                 if r["design"] == "geographic" and r["fold"] == "mean"}
    with SUMMARY.open(encoding="utf-8") as handle:
        volumes = {r["eruption"]: r for r in csv.DictReader(handle)}
    assert volumes.keys() == field.keys()
    for slug, row in volumes.items():
        expected = field[slug]
        assert row["geographic_measured_n"] == expected["measured"]
        assert row["geographic_minimum_n"] == expected["minima"]
        assert row["observations"] == expected["held_out"]
        for key in ("measured_negative_log_score", "measured_coverage95", "minimum_negative_log_score"):
            value = row[f"geographic_{key}"]
            if expected[key] == "":
                assert value == ""
            else:
                assert float(value) == pytest.approx(float(expected[key]), rel=1e-10)


def test_populated_folds_weight_equally_within_each_design():
    kinds = {i: ("point", i == 5) for i in range(2, 6)}
    rows = [dict(design=d, fold=f, row_id=i, kind="point", cdf=p, log_score=-score)
            for d, f, i, p, score in [("geographic", 0, 2, .5, 1), ("geographic", 0, 3, .5, 3),
                                       ("geographic", 1, 4, .99, 8), ("geographic", 2, 5, .8, 50),
                                       ("distal", 0, 5, .99, 200)]]
    by_design = {r["design"]: r for r in holdout_summary(kinds, rows) if r["fold"] == "mean"}
    geo = by_design["geographic"]
    assert geo["measured_negative_log_score"] == 5
    assert geo["measured_coverage95"] == .5
    assert geo["minimum_negative_log_score"] == pytest.approx(-math.log(.2))
    assert by_design["distal"]["measured_coverage95"] is None
