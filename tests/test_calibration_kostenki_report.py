"""Section-mean classification and fixed-grid control selection."""

from copy import deepcopy

import pytest

from benchmarks.wrapped_angular import calibration_kostenki_report as report


def test_control_order_and_split_coverage():
    weights = [.2, .1, .1, .2, .3, .1]
    scales = [.55, .3, .3, .55, .3, .9]
    fractions = [.5, .5, .5, .5, 0., 0.]
    assert report.control_indices(weights, scales, fractions) == [4, 1, 0, 5]
    with pytest.raises(ValueError):
        report.control_indices(weights[1:], scales, fractions)


def test_report_type_counts_are_stable_and_do_not_change_history():
    rows = []
    for i, (identifier, site, setting, trace, p) in enumerate([
        ("P06-K14", 0, "land", "named", .99),
        ("wall", 1, "land", "named", .4),
        ("bed", 1, "offshore", "named", .01),
        ("entry", 0, "land", "compiler", .3),
    ]):
        rows.append(dict(row_id=str(i), evidence_id=identifier, site_bed=str(site), setting=setting,
                         trace=trace, cdf=str(p), high=int(p > .975), low=int(p < .025), ambiguous="0",
                         distal="1", fold="3"))
    original = deepcopy(rows)
    result = report.counts(rows)
    assert rows == original
    assert [r["count"] for r in result] == [4, 3, 2, 1, 2, 2, 1, 1]
    assert [r["high"] for r in result] == [1, 0, 1, 0, 0, 0, 0, 0]
    assert [r["low"] for r in result] == [1, 1, 0, 0, 1, 1, 0, 0]
    assert [r["compiler"] for r in result] == [1, 1, 0, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="crosswalk"):
        report.counts(rows+rows)
    rows[0]["high"] = 0
    with pytest.raises(ValueError, match="status"):
        report.counts(rows)


def test_tail_controls_all_thresholds_offline(monkeypatch):
    # Synthetic fields only; the historical count table has an independent hash
    # and its prior published entries stay fixed.
    monkeypatch.setattr(report.b, "STEPS", (64, 128, 256))
    synthetic = report.b.Law([.1, .7, .2], [-3., .1, -.2], [.5, .2, 1.], [.09, .09, .125])
    rows = report.tables(synthetic, dict(noise=[.3, .3, .5], fraction=[0., 0., .5]))
    assert len(rows["controls"]) == 12 and len(rows["survival"]) == 3
    assert len(rows["populations"]) == 8
    assert {x["packet_index"] for x in rows["controls"]} == {1, 2}
    for table in rows.values():
        assert len(report.encode(table).splitlines()) == len(table)+1
