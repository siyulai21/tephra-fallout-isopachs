"""Replay additions of non-overlapping fallout beds in registered reported tables."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
import json
import re

from src.empirical_isopach.core.catalog import data_directory, datasets


def sum_beds(beds, incomplete=False):
    """Add positive cm thicknesses and interval endpoints, preserving open bases."""
    low = high = Decimal(0)
    for bed in beds.split("+"):
        match = re.fullmatch(r"(>?)(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?", bed)
        if not match:
            raise ValueError(f"Invalid bed: {bed}")
        prefix, left, right = match.groups()
        a, b = Decimal(left), Decimal(right or left)
        if a <= 0 or b < a or (prefix and right):
            raise ValueError(f"Invalid bed: {bed}")
        incomplete |= bool(prefix)
        low += a
        high += b
    if incomplete:
        return "lower_limit", None, low, None, None
    if low < high:
        return "interval", None, None, low, high
    return "measurement", low, None, None, None


def verify(record):
    root = data_directory()
    audit = json.loads((root / record["audit"]).read_bytes())
    rules = audit["bed_sums"]
    incomplete = set(rules["incomplete_sections"])
    with (root / record["reported_file"]).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = {row["EvidenceID"] for row in rows}
    assert len(ids) == len(rows) == audit["rows_fitted"] and "" not in ids
    assert len({(float(r["Lon"]), float(r["Lat"])) for r in rows}) == audit["distinct_fitted_coordinates"]
    assert Counter(r["Kind"] for r in rows) == audit["reported_events"]
    assert {r["EvidenceID"] for r in rows if not r["Beds_cm"]} == set(rules["direct_totals"])
    assert incomplete <= ids - set(rules["direct_totals"])
    count = 0
    for row in rows:
        if not row["Beds_cm"]:
            continue
        key = row["EvidenceID"]
        expected = sum_beds(row["Beds_cm"], key in incomplete)
        fields = ("Thickness", "Limit_cm", "Lower_cm", "Upper_cm")
        actual = (row["Kind"], *(Decimal(row[k]) if row[k] else None for k in fields))
        assert actual == expected, (key, actual, expected)
        count += 1 + row["Beds_cm"].count("+")
    assert count == rules["components"]
    print(f"{record['slug']}: verified {count} beds and {len(rows)} reported constraints")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    records = {r["slug"]: r for r in datasets()}
    parser.add_argument("slug", choices=records)
    verify(records[parser.parse_args().slug])
