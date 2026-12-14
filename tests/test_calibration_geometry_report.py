"""Check geometry replay boundaries with manufactured rows."""

import pytest

from benchmarks.wrapped_angular.calibration_geometry_report import replay


def records(name):
    saved = dict(mode="crosswind-polar", axis=1., inner_radius_km=3., support=0., upwind_variance=[.4]*16)
    changed = dict(saved, inner_radius_km=3.+1.e-12)
    box = dict(diagonal=[20., 22.], residual=[.8, 2.], width=[0., .7])
    row = dict(survey=name, input_sha256=name, metadata_sha256="header", posterior_sha256="packet",
               saved=saved, recomputed=changed, box=box)
    extra = dict(survey=name, input_sha256=name, r_max=10., coordinate_factor=10., saved_box=box)
    return row, extra


def test_previous_withholding_and_failures_are_preserved():
    first, extra = records("reference")
    second, bad = records("failed")
    third, missing = records("omitted")
    bad["saved_box"] = dict(bad["saved_box"], width=[0., .3])
    missing["failure"] = "unavailable"
    frame = replay([first, second, third], [extra, bad, missing])
    assert list(frame.status) == ["complete", "replay-failure", "generation-failure"]
    assert frame.previous[0] == "different-geometry" and 0. < frame.cdf_upper[0] < 1.
    assert frame.cdf_upper.isna().sum() == 2
    assert list(frame.failure[1:]) == ["ValueError: Different event or exact observations", "unavailable"]


def test_wrong_edition_or_reordered_surveys_fail():
    first, a = records("a")
    second, b = records("b")
    with pytest.raises(ValueError, match="order"):
        replay([first, second], [b, a])
    with pytest.raises(ValueError, match="digest"):
        replay([first], [dict(a, input_sha256="new")])
