"""Holdout scoring must use source evidence without changing fitted events."""
import math

import pytest

from benchmarks.wrapped_angular.field_validation import REPORT, ROOT, holdout_summary, input_kinds, render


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
