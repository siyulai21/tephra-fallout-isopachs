"""Validate the matched outer holdouts and Hudson campaign refits."""

import json

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular.calibration_blocks import paired_outer
from benchmarks.wrapped_angular.calibration_runs import STUDY


def test_real_data_pairs_exclude_minima_and_share_geographic_weights():
    rows = []
    for design in ("geographic", "distal"):
        for site, fold in enumerate((0, 1, 1, 1)):
            rows.append(dict(
                row_id=site, design=design, fold=fold if design == "geographic" else 0,
                measured=site < 3, log_score=-site if design == "distal" else 0., cdf=.5, beyond=True,
                nearest_km=1.,
            ))
    scores = paired_outer(pd.DataFrame(rows))
    assert scores["measured"] == 3
    assert scores["delta_nll"] == .75
    assert scores["site_delta_nll"] == 1.


def test_hudson_forecast_receipts_and_group_denominators():
    groups = pd.read_csv(STUDY / "field/hudson-groups.csv")
    checks = json.loads((STUDY / "field/hudson-checks.json").read_text())
    for name, block in groups.groupby("held_group"):
        measured = block.loc[block.kind == "point"]
        results = checks["groups"][name]
        assert len(block) == results["test"] == 123 - results["train"]
        assert len(measured) == results["measured"]
        for design in ("geographic", "group"):
            scores = results[design]
            assert measured[f"{design}_nll"].mean() == pytest.approx(scores["nll"])
            assert measured[f"{design}_cdf"].between(.025, .975).mean() == pytest.approx(scores["coverage95"])
            error = np.log(measured[f"{design}_bed_cm"] / measured.measured_cm)
            assert error.abs().mean() == pytest.approx(scores["mean_absolute_log_error"])
