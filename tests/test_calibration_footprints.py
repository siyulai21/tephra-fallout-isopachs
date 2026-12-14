"""Check the two historical grids, hidden-lobe target and paired model contrasts."""

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular.calibration_design import MODES
from benchmarks.wrapped_angular.calibration_footprints import (
    DISK_SCRAMBLES, FROZEN, LEVELS, SCRAMBLES, disk, grid, pair_scores, parts,
)
from benchmarks.wrapped_angular.calibration_reference import log_fields


def test_one_perfect_map_distinguishes_volume_without_changing_low_contours():
    name = "invisible_sector-90"
    nodes = [grid(FROZEN / name, seed)["truth_log_cm"][0] for seed in SCRAMBLES]
    nodes.extend(log_fields("invisible_sector", disk(seed))[0] for seed in DISK_SCRAMBLES)
    forecasts = np.tile(np.concatenate(nodes), (3, 1))
    rows = list(parts(name, forecasts))
    assert len(rows) == 4
    for seed in SCRAMBLES:
        base, hidden = [r for r in rows if r["scramble"] == seed]
        assert base["truth"] != hidden["truth"]
        assert base["iou_0.5"] == hidden["iou_0.5"] == base["iou_2"] == hidden["iou_2"] == 1.
        assert base["disk_map_km3"] == hidden["disk_map_km3"] == base["disk_truth_km3"]
        assert hidden["disk_truth_km3"] - base["disk_truth_km3"] == pytest.approx(np.pi*12.5, rel=1.e-6)
        assert base["disk_coverage95"] == 1. and hidden["disk_coverage95"] == 0.


def test_paired_scores_keep_missing_contours_and_check_observation_identity():
    volumes, maps = [], []
    for j, mode in enumerate(MODES[:2]):
        keys = dict(survey="test", truth="one", mode=mode)
        volumes.append(dict(**keys, covered=1, abs_log_error=j, log_error=-j,
                            log_width=1., interval_score=1., draw_abs_log_error=j,
                            passed=1-j, observations_sha256="same"))
        for k, seed in enumerate(SCRAMBLES):
            iou = {f"iou_{level:g}": .1*(j+k) for level in LEVELS}
            if j and k:
                iou["iou_32"] = np.nan
            maps.append(dict(**keys, scramble=seed, coverage95=.9-.1*j,
                             disk_coverage95=np.nan, **iou))
    scores = pd.DataFrame(volumes)
    spatial = pd.DataFrame(maps)
    [row] = pair_scores(scores, spatial)
    assert row["delta_abs_log_error"] == 1 and row["both_pass"] == 0
    assert row["delta_iou_8"] == pytest.approx(.1) and np.isnan(row["delta_iou_32"])
    assert row["delta_coverage95"] == pytest.approx(-.1)
    with pytest.raises(ValueError, match="both spatial grids"):
        list(pair_scores(scores, spatial.iloc[:-1]))
    scores.loc[0, "observations_sha256"] = "different"
    with pytest.raises(ValueError, match="Different paired data"):
        list(pair_scores(scores, spatial))
