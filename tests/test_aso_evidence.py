"""Reproduce the audited Aso-4 cruise positions and source table."""
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from benchmarks.aso_revision import RAW, revised_table


def test_cruise_corrections_preserve_measured_thickness_and_row_order():
    original = pd.read_csv(RAW)
    ledger = pd.DataFrame(columns=["csv_row", "s2_reference", "s2_sheet_row"])
    revised = revised_table(ledger, coordinate_only=True)
    expected = original.copy()
    expected.loc[3, "Lat"] = 34.5
    expected.loc[6, "Lon"] = 146.
    pd.testing.assert_frame_equal(revised[original.columns], expected)
    assert revised.loc[3, "Thickness"] == 7. and revised.loc[6, "Thickness"] == 6.
    bounded = revised_table(ledger)
    assert bounded.Kind.ne("measurement").sum() == 4
    assert list(bounded.index) == list(original.index)


def test_registered_source_revision_reproduces_from_immutable_raw_and_ledger():
    ledger = pd.read_csv("data/audits/Aso-4/row-ledger.csv")
    path = Path("data/eruptions/Aso-4_reviewed.csv")
    assert revised_table(ledger).to_csv(index=False) == path.read_text()
    audit = json.loads(Path("data/audits/Aso-4/provenance.json").read_text())
    assert sha256(path.read_bytes()).hexdigest() == audit["cases"]["principal"]["sha256"]
