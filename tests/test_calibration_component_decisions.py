"""Comparison, common-shift witness and conflicting direct-route controls."""

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_component_decisions as decision
from benchmarks.wrapped_angular import calibration_component_precision as precision
from benchmarks.wrapped_angular import calibration_component_report as report


def mock():
    targets = [dict(row_id=i, evidence_id=str(i), trace="compiler" if i < 18 else "named",
                    setting="offshore" if i == 20 else "land", archived_survival=.01) for i in range(21)]
    adjusted = {}
    metadata = []
    for route, i in decision.ROUTES:
        p = np.tile([.009, .011], (21, 1))
        z = np.array([-2., -1.99])
        a = np.r_[.8, p[:, 0]]
        b = np.r_[.81, p[:, 1]]
        raw = precision.Interval(.5*(a+b), a, b, .0)
        adjusted[route, i] = (raw, z, p, 1.e-9)
        metadata.append(dict(route=route, node=i, log_normalizer=0.))
    return dict(targets=targets), metadata, adjusted


def test_mixed_witnesses_and_simultaneous_fraction():
    history, metadata, adjusted = mock()
    adjusted[0, 3][2][1] = (.1, .12)
    adjusted[0, 7][2][2] = (.1, .11)
    adjusted[0, 0][2][0] = (.02, .03)
    adjusted[0, 8][2][0] = (.1, .12)
    adjusted[0, 9][2][3] = (.02, .03)
    _, rows, _ = decision.measurements(history, adjusted, metadata)
    targets = history["targets"]
    grid = [dict(row_id=k, method=m, status="open") for k in range(21) for m in ("intercept", "broad")]
    sites, counts, witnesses = decision.summaries(targets, rows, grid)
    all_sites = witnesses[0]
    assert all_sites["any_witness"] == 3 and all_sites["high_to_covered"] == 2
    assert all_sites["common_high_to_covered"] == 1 and all_sites["best_nodes"] == "3 7"
    assert sites[0]["node_a"] == 1 and sites[0]["node_b"] == 8 and sites[0]["changed_nodes"] == ""
    assert all(a["high"]+a["covered"]+a["low"]+a["open"] == a["n"] for a in counts)


def test_direct_conflict_writes_every_comparison_before_failure(tmp_path):
    history, metadata, adjusted = mock()
    adjusted[1, 32][2][0] = [.12, .15]
    with pytest.raises(ValueError, match="disagrees"):
        report.tables(tmp_path, dict(history=history), metadata, adjusted, False)
    for name in ("controls", "evidence", "nodes", "direct"):
        assert len((tmp_path/(name+".csv")).read_text().splitlines()) == report.COUNTS[name]+1
    assert not (tmp_path/"witnesses.csv").exists()


def test_uninformative_overlap_separated_from_useful_agreement():
    history, metadata, adjusted = mock()
    for route in (0, 1):
        adjusted[route, 0][1][0] = -np.inf
    adjusted[0, 0][2][0] = (0., 1.)
    rows = decision.controls(adjusted, history["targets"])
    assert all(a["passed"] for a in rows)
    assert [a["observable"] for a in rows if a["uninformative"]] == ["evidence", "0"]


def test_replay_all_report_tables(tmp_path):
    history, metadata, adjusted = mock()
    record = dict(history=history)
    files = report.tables(tmp_path, record, metadata, adjusted, False)
    assert files == report.tables(tmp_path, record, metadata, adjusted, True)
    assert files[1]["smallest_control_overlap"] > 0.
    assert len(files[0]) == len(report.COUNTS) == 9
    (tmp_path/"controls.csv").write_text("changed")
    with pytest.raises(ValueError, match="Changed controls"):
        report.tables(tmp_path, record, metadata, adjusted, True)
