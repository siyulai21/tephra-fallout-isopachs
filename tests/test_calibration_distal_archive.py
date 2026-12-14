"""Independent consistency checks on published conditional and omission summaries."""

from collections import Counter
import csv
import gzip
from pathlib import Path

import pytest


BASE = Path(__file__).resolve().parents[1]/"comparisons/wrapped-angular-covariance/calibration/distal"


def records(label):
    path = BASE/(label+".csv")
    with (path.open() if path.exists() else gzip.open(str(path)+".gz", "rt")) as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("label", ["summaries", "profiles", "omissions", "cells", "contrasts", "contrast-omissions"])
def test_threshold_widening_has_no_effect_at_this_precision(label):
    rows = records(label)
    groups = {}
    for item in rows:
        margin = item.pop("margin")
        groups.setdefault(margin, []).append(item)
    assert len(groups) == 2 and groups["0.0"] == groups["1e-09"]


def test_measured_and_bounded_tail_counts_by_report():
    distal = [x for x in records("reports") if float(x["radius_km"]) > float(x["max_train_km"])]
    assert len(distal) == 377 and len({(x["eruption"], x["row_id"]) for x in distal}) == len(distal)
    expected = {
        "measurement": (267, 55, 55, 4, 4), "minimum": (23, 9, 23, 0, 0),
        "upper": (52, 0, 19, 0, 52), "interval": (35, 2, 5, 2, 3),
    }
    for kind, counts in expected.items():
        rows = [x for x in distal if x["kind"] == kind]
        values = (len(rows), sum(float(x["cdf_lower"]) > .975 for x in rows),
                  sum(float(x["cdf_upper"]) > .975 for x in rows),
                  sum(float(x["cdf_upper"]) < .025 for x in rows),
                  sum(float(x["cdf_lower"]) < .025 for x in rows))
        assert values == counts
    entries = [x for x in records("omissions") if x["population"] == "all" and int(x["removed"])]
    assert min(float(x["high_lo"]) for x in entries) > .0977
    assert min(float(x["imbalance_lo"]) for x in entries) < 0. < min(float(x["imbalance_hi"]) for x in entries)


def test_support_counts_do_not_imply_multiple_independent_angular_tests():
    matched = [r for r in records("cells") if r["view"] == "angular_support" and float(r["margin"]) == 0.
               and r["kind"] == "measurement" and int(r["eligible"])]
    angular = [r for r in matched if r["question"] == "angular"]
    assert Counter(r["eruption"] for r in angular) == {"mocho-neltume": 2}
    radial = [r for r in matched if r["question"] == "radial"]
    assert (sum(int(r["target"]) for r in radial), sum(int(r["reference"]) for r in radial)) == (74, 78)
    assert len({r["named"] for r in radial}) == 15
    active = [x for x in records("contrast-omissions") if x["population"] == "measurement" and
              x["question"] == "radial" and x["band"] == "combined" and int(x["removed"])]
    assert active and all(float(x["imbalance_lo"]) > 0. for x in active)
