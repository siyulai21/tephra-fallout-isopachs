"""Check section arithmetic and the link between preserved beds and the source register."""

import csv
from decimal import Decimal

import pytest

from benchmarks.bed_sums import sum_beds, verify
from src.empirical_isopach.core.catalog import data_directory, datasets


def test_add_distinct_beds_without_inventing_an_upper_endpoint():
    assert sum_beds("0.6-0.7+0.1-0.2+0.5-0.7") == (
        "interval", None, None, Decimal("1.2"), Decimal("1.6"))
    assert sum_beds("2.3-2.4+0.2-0.3+>1.4") == (
        "lower_limit", None, Decimal("3.9"), None, None)
    assert sum_beds("0.3-0.6+0.2-0.7", incomplete=True) == (
        "lower_limit", None, Decimal("0.5"), None, None)
    for bad in ("", "0", "1+0", "0.5-0.2", ">2-3", "1++2", "1+soil"):
        with pytest.raises(ValueError):
            sum_beds(bad)


def test_oldoinyo_lengai_reconciles_field_register_and_early_sections():
    record = next(r for r in datasets() if r["slug"] == "oldoinyo-lengai-2007")
    verify(record)
    with (data_directory() / record["reported_file"]).open(newline="", encoding="utf-8") as f:
        rows = {r["EvidenceID"]: r for r in csv.DictReader(f)}
    assert set(rows) == {f"OL-{i:03}" for i in range(1, 147) if i not in {109, 141, 146}} | {
        "OL-W", "OL-S", "OL-E"}
    assert rows["OL-066"]["Lon"] == "35.88070000"
    assert rows["OL-068"]["Thickness"] == "8.7"
    assert rows["OL-122"]["Limit_cm"] == "2.7"
    assert rows["OL-W"]["Limit_cm"] == "51"
    assert (rows["OL-S"]["Lower_cm"], rows["OL-S"]["Upper_cm"]) == ("84", "85")
    assert rows["OL-E"]["Limit_cm"] == "1"
