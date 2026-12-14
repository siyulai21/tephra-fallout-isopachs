"""Controls for re-ranking the continuous approximation ledger and carrying numerical failures."""

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_oracle_coupled_report as report
from benchmarks.wrapped_angular.calibration_oracle_coupled_fit import solve


def design():
    # Every design uses the full 882 recorded transported indices.
    n = report.SHAPE_COUNT
    radius = 2.
    target = np.linspace(3., 4., n)[None]
    answer = solve(np.eye(1), target, target[0]**2, radius)
    offsets = np.full(n, .1)
    offsets[1] = .2
    checked = dict(index=1, low=target[0, 1]-radius, high=target[0, 1]-radius)
    info = dict(**answer.diagnostics, radius=radius, winner=1, direct=[checked], norm=answer.norms[1],
                multiplier=answer.multipliers[1], sensitive=0)
    return info, radius, answer.low, answer.high, answer.vectors[:, 1], offsets, .01


def test_winner_includes_error_allowance_and_a_direct_check():
    sample = design()
    record, low, high = report.witnesses(*sample)
    assert record["passed"] and record["index"] == 1 and record["upper_index"] == 0
    assert low[1] == pytest.approx(1.+1./881.-.21)
    assert high[0] == pytest.approx(1.11)
    sample[0]["direct"][0]["low"] += 1.e-4
    assert not report.witnesses(*sample)[0]["passed"]
    sample[0]["direct"] = []
    with pytest.raises(ValueError, match="dense"):
        report.witnesses(*sample)


def test_finer_grid_bound_is_combined_before_minimizing():
    # Minima alone do not identify the best simultaneous lower witness.
    rows = {}
    grids = {}
    for i, (n, m) in enumerate(report.PARTITIONS):
        group = []
        for scale in report.SCALES:
            for power in report.POWERS:
                detail, low, high = report.witnesses(*design())
                low = low.copy()
                low[1-i] = .74
                low[i] = .76
                row = dict(**detail, scale=scale, power=power, shape="fork", seed=191411,
                           rings=n, bearings=m, mode="local-direction")
                row.update(lower=.74, index=1-i)
                group.append((row, low, high))
        rows[n] = report.rank(group)
        grids[n] = report.Grid(n, m).outer(3.8)
    combined = report.combine(rows, grids)
    assert combined["passed"] and combined["scale"] == 3. and combined["power"] == 1.
    assert combined["index"] == 0 and combined["continuum_lower"] == .76
    assert combined["coarse_lower"] == combined["fine_lower"] == .74
    rows[256][2][-1, -1] = .01
    failed = report.combine(rows, grids)
    assert not failed["passed"] and failed["nesting_excess"] > 0.


def test_all_control_entries_are_required():
    assert len(list(report.members())) == 24
    with pytest.raises(ValueError, match="candidate class"):
        report.rank([])
    with pytest.raises(ValueError, match="controls"):
        report.controls({"manufactured": []})
