"""Independent replay of both grids and the hidden-lobe contrasts."""

from pathlib import Path

import pytest

from benchmarks.wrapped_angular import calibration_footprint_summary as audit


SOURCE = (Path(__file__).resolve().parents[1] / "comparisons" / "wrapped-angular-covariance" /
          "calibration" / "historical")


def test_double_absence_omits_two_whole_networks():
    audit.report(SOURCE, verify=True)
    rows = list(audit.summaries(SOURCE))
    assert len(rows) == 48
    for row in rows:
        if row["truth"] == "hidden":
            assert row["scored"] == 2
        elif row["metric"] == "iou_32":
            assert row["scored"] == 10
            assert row["missing"].split() == [
                "diffuse_global_tail-distant", "diffuse_global_tail-local",
            ]
        elif row["metric"] not in audit.DISK:
            assert row["scored"] == 12


def test_indistinguishable_low_contours_and_two_grid_requirement():
    rows = audit.records(SOURCE/"footprints.csv", 84)
    with pytest.raises(ValueError, match="Incomplete grid pair"):
        audit.paired_grids(rows[:-1])
    with pytest.raises(ValueError, match="repeated scramble"):
        audit.paired_grids(rows + [rows[0]])
    hidden = next(r for r in rows if r["truth"] == "hidden")
    hidden["iou_0.5"] = "0"
    with pytest.raises(ValueError, match="Hidden lobe changed"):
        audit.paired_grids(rows)


def test_single_valid_grid_is_not_an_iou_pair():
    rows = audit.records(SOURCE/"footprints.csv", 84)
    pairs = audit.records(SOURCE/"pairs.csv", 28)
    row = next(r for r in rows if r["mode"] == audit.MODES[0] and r["iou_32"])
    row["iou_32"] = ""
    grouped = audit.paired_grids(rows)
    assert "iou_32" not in grouped[row["mode"], row["truth"], row["survey"]]
    with pytest.raises(ValueError, match="Unresolved"):
        audit.check_pairs(pairs, grouped)
