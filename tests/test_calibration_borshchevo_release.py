"""Independent archival checks on the Borshchevo wall reading and its position alternatives."""

from collections import Counter
import csv
from hashlib import sha256
import json
from math import exp, fsum, log
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]/"comparisons/wrapped-angular-covariance/calibration/borshchevo"


def rows(name):
    with (ROOT/(name+".csv")).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_archived_fits_are_paired_across_software_editions():
    a, b = [json.loads((ROOT/name).read_bytes()) for name in ("fit.json", "archive-fit.json")]
    assert a["matches_report"] and not b["matches_report"]
    assert a["commit"].startswith("4fcad031") and b["commit"].startswith("61df518f")
    assert a["engine_sha256"] != b["engine_sha256"] and a["default"] != b["default"]
    assert a["posterior"] == b["posterior"] and a["array_identity"] == b["array_identity"]
    assert not a["warnings"] and not b["warnings"]
    for r in (a, b):
        assert r["replicated"]["continuation"] == "crosswind-polar"
        assert r["training_count"] == 130 and len(r["excluded"]) == 35
        assert all(not v["fallback_candidates"] and v["final_max"] < 1e-13 for v in r["medians"].values())
    expected = json.loads((ROOT/"receipt.json").read_bytes())["hashes"]
    assert all(sha256((ROOT/key).read_bytes()).hexdigest() == value for key, value in expected.items())


def test_both_predictions_match_the_original_geographic_holdout():
    pairs, forecasts = rows("between_engines"), rows("forecasts")
    assert len(pairs) == len(forecasts) == 55
    assert [r["row_id"] for r in pairs] == [r["row_id"] for r in forecasts]
    for key in ("error_bed_median_cm", "error_primary_median_cm", "error_cdf", "error_log_score"):
        assert max(abs(float(r[key])) for r in pairs) == 0.
        assert max(abs(float(r[key])) for r in forecasts) < 1e-13
    assert sum(r["reported_minimum"] == "True" for r in forecasts) == 5
    wall, = [r for r in forecasts if r["row_id"] == "122"]
    assert wall["reported_minimum"] == "False"
    normal = NormalDist()
    p = float(wall["original_cdf"])-1e-9
    ceiling = 12*exp(-(.045**.5)*(normal.inv_cdf(p)-normal.inv_cdf(.975)))
    bed, = [r for r in rows("checks") if r["field"] == "bed"]
    assert float(bed["archive_upper_cm"]) == pytest.approx(ceiling, abs=1e-11, rel=1e-12)


def test_archive_mixture_cdf_and_wall_upper_at_all_sampled_positions():
    with np.load(ROOT/"marginals.npz", allow_pickle=False) as packet:
        means, variances = packet["bed_mean"], packet["bed_variance"]
        weights = packet["weights"]
    assert means.shape == variances.shape == (8192, 33)
    total = fsum(weights)
    assert abs(total-1.) < 1e-10
    locations = rows("locations")
    quantiles = {r["site"]: r for r in rows("quantiles")
                 if r["field"] == "bed" and float(r["probability"]) == .975}
    assert len(quantiles) == len(locations)+1 == 34
    upper = float(quantiles["continuous_disk"]["sensitive_upper_cm"])
    assert upper < .80619 and 12./upper > 14.88
    normal = NormalDist()
    for i, item in enumerate(locations):
        value = float(quantiles[item["site"]]["upper_cm"])
        assert .77345 < value < .77679
        cdf = fsum(w*normal.cdf((log(value)-m)/s)
                   for w, m, s in zip(weights, means[:, i], np.sqrt(variances[:, i]), strict=True))/total
        assert cdf == pytest.approx(.975, abs=1e-10, rel=0.)


def test_reading_and_range_results_survive_the_registered_allowances():
    assert Counter(r["status"] for r in rows("cuts")) == {"high": 408}
    assert Counter((r["scenario"], r["compatible"]) for r in rows("intervals")) == {
        ("below_1", "low|covered|high"): 68,
        ("up_to_25", "low|covered|high"): 68,
        ("usual", "high"): 68,
    }
    assert min(float(r[k]) for r in rows("quantiles") for k in ("left_margin", "right_margin")) > 1e-9
