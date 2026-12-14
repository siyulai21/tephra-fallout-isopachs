"""Artificial tail, report semantics and support geometry in the distal study."""

from itertools import product
from math import log, nextafter

import pytest

from benchmarks.wrapped_angular import calibration_distal as study


def test_endpoints_and_strict_cdf_ties():
    assert [study.tail(q) for q in (0., .025, .975, 1.)] == [-1, 0, 0, 1]
    assert study.tail(nextafter(.025, 0.)) == -1
    assert study.tail(nextafter(.975, 1.)) == 1
    # The score at a reported point is a log density, possibly positive.
    point = study.endpoint("measurement", .975, 3., 10., 20.)
    minimum = study.endpoint("minimum", .975, 3., 10., 20.)
    assert point["log_ratio_at_report"] == pytest.approx(-log(2.))
    assert minimum["event_mass"] is None
    assert study.row_score(point) == (0, 0, 0, 0, 0, 0)
    assert study.row_score(point, 1.e-9) == (0, 1, 0, 0, 0, 1)
    assert study.row_score(minimum) == (0, 1, 0, 0, 0, 1)
    forced = study.endpoint("minimum", .98, 2., 1., 30.)
    assert study.row_score(forced) == (1, 1, 0, 0, 1, 1)
    forced_low = study.endpoint("upper", .01, log(.01), 1., .03)
    assert study.row_score(forced_low) == (0, 0, 1, 1, -1, -1)
    finite = study.endpoint("interval", .02, log(.96), 2., 1.)
    assert finite["cdf_upper"] == pytest.approx(.98)
    assert study.row_score(finite) == (0, 1, 0, 1, -1, 1)
    assert finite["log_ratio_at_report"] is None
    overshoot = study.endpoint("interval", .04, log(.9600000001), 2., 1.)
    assert overshoot["cdf_upper"] == 1. and overshoot["overshoot"] > 0.
    underflow = study.endpoint("upper", 0., -1.e5, 1., .001)
    assert underflow["underflow"] == 1


@pytest.mark.parametrize("kind,q,score", [
    ("upper", .5, log(.501)), ("interval", .01, log(.992)),
    ("measurement", .2, float("nan")), ("minimum", -.01, 0.),
    ("upper", .8, 1.), ("lower", .1, -.1),
])
def test_bad_endpoints(kind, q, score):
    with pytest.raises(ValueError):
        study.endpoint(kind, q, score, 1., .5)


def test_independent_completions_attain_each_imbalance_bound():
    rows = [
        study.endpoint(kind, q, score, 1., 2.)
        for kind, q, score in (("minimum", .01, -1.), ("minimum", .999, -1.),
                               ("upper", .6, log(.6)), ("interval", .1, log(.2)))
    ]
    choices = [[r["cdf_lower"], (r["cdf_lower"]+r["cdf_upper"])/2, r["cdf_upper"]] for r in rows]
    sums = [sum(map(study.tail, x)) for x in product(*choices)]
    low, high = (sum(study.row_score(row)[j] for row in rows) for j in (4, 5))
    assert (min(sums), max(sums)) == (low, high)


def test_support_wrap_training_type_and_radius_boundaries():
    observed = [(49., 178., True), (50., -158.5, False), (100., 35., True)]
    support = study.bearing_support
    assert support(observed, 110., 179., 100.) == dict(angular_support=1, measured_support=0)
    assert support(observed, 110., 178.99, 100.)["angular_support"] == 0
    assert support(observed, 110., 35., 100.)["measured_support"] == 1
    assert support(observed, 110., -325., 100.)["measured_support"] == 1
    assert support(observed, 0., 179., 100.)["angular_support"] is None
    assert support(observed, 5., None, 100.)["angular_support"] is None
    assert [study.radial_class(r, 100.) for r in (80., 80.1, 100., 100.1, 125., 125.1)] == [
        "inner", "rim", "rim", "near", "near", "far",
    ]
    with pytest.raises(ValueError):
        support([], 4., 20., 0.)


def test_links_transitive_before_outcome_restriction():
    named = dict(a="A", b="B", c="C", d="D", e="C", f="F")
    links = [(3, "a"), (3, "b"), (4, "b"), (4, "c"), (7, "e"), (7, "d")]
    assert study.broad_groups(named, links) == dict(a="A", b="A", c="A", d="A", e="A", f="F")
    assert named["d"] == "D"
