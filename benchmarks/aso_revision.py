"""Regenerate the source-backed Aso-4 coordinate and thickness-bound corrections."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/eruptions/Aso-4_tephra.csv"
INPUT_SHA256 = "802f22266d905b8d10c0535a7767e7bd83fb7f797692ea869095a3fa410360d8"


def revised_table(ledger, coordinate_only=False):
    assert sha256(RAW.read_bytes()).hexdigest() == INPUT_SHA256
    table = pd.read_csv(RAW)
    table["Kind"] = "measurement"
    table["Limit_cm"] = np.nan
    if not coordinate_only:
        for row, kind, value in ((43, "upper_limit", 10.), (52, "lower_limit", 3.),
                                 (53, "lower_limit", 6.7), (55, "lower_limit", 7.)):
            table.loc[row - 2, ["Kind", "Limit_cm"]] = [kind, value]
    # Retain the individual cruise readings and the order of the original rows.
    assert table.loc[3, "Lat"] == 30.5 and table.loc[6, "Lon"] == 140.
    table.loc[3, "Lat"] = 34.5
    table.loc[6, "Lon"] = 146.
    for row in ledger.itertuples():
        if pd.notna(row.s2_reference):
            table.loc[row.csv_row - 2, "Refs"] = (
                f"{row.s2_reference}; compiled by Takarada & Hoshizumi (2020), S2 row {int(row.s2_sheet_row)}"
            )
    return table
