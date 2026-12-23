"""Check section metadata against source records without invoking a model."""
import csv
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CASES = json.loads((DATA / "datasets.json").read_text(encoding="utf-8"))["datasets"]
REGISTER = DATA / "inputs/section-completeness.csv"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def records():
    rows = read(REGISTER)
    header = (ROOT / "templates/sections.csv").read_text().strip().split(",")
    assert list(rows[0]) == header
    result = {}
    for row in rows:
        key = row["Input"], row["SectionID"]
        assert key not in result, key
        assert row["SectionCompleteness"] in {"complete", "partial", "unknown"}, key
        assert row["Basis"].strip(), key
        result[key] = row
    return result


def sources(case):
    path = DATA / case.get("phases_file", case.get("reported_file", case["file"]))
    groups = defaultdict(list)
    ids = set()
    for row in read(path):
        if row.get("Pseudo", "").strip().lower() in {"yes", "true", "1"}:
            continue
        evidence = row["EvidenceID"]
        assert evidence.strip() and "|" not in evidence and evidence not in ids, (path, evidence)
        ids.add(evidence)
        section = row["SectionID"] if "phases_file" in case else evidence
        assert section.strip()
        groups[path.name, section].append(row)
    assert groups, path
    return groups


def test_every_section_has_one_current_decision():
    remaining = records()
    for case in CASES:
        for key, beds in sources(case).items():
            assert key in remaining, key
            record = remaining.pop(key)
            assert record["EvidenceIDs"].split("|") == sorted(r["EvidenceID"] for r in beds), key
            assert len({(Decimal(r["Lon"]), Decimal(r["Lat"])) for r in beds}) == 1, key
            if "phases_file" not in case:
                continue
            if record["SectionCompleteness"] == "complete":
                assert all(r["Kind"] != "lower_limit" for r in beds), key
                assert len(beds) == 1 or all(r["Phases"] != "ALL" for r in beds), key
                units = [u for r in beds if r["PhaseAttribution"] == "certain"
                         for u in r["Phases"].split("+")]
                assert len(units) == len(set(units)), key
    assert not remaining, list(remaining)[:5]


def endpoints(row):
    if row["Kind"] == "interval":
        return Decimal(row["Lower_cm"]), Decimal(row["Upper_cm"])
    if row["Kind"] == "upper_limit":
        return Decimal(0), Decimal(row["Limit_cm"])
    assert row["Kind"] == "measurement", row["EvidenceID"]
    value = Decimal(row["Thickness"])
    return value, value


@pytest.mark.parametrize("slug", ["b-tm", "aira-osumi", "soufriere-st-vincent-2021",
                                   "kelud-2014", "oldoinyo-lengai-2007"])
def test_complete_stacks_agree_with_same_section_in_survey(slug):
    """Use separately tabulated totals only to audit co-logged beds."""
    case = next(c for c in CASES if c["slug"] == slug)
    survey = DATA / case.get("expanded_survey", case)["reported_file"]
    totals = {r["EvidenceID"]: r for r in read(survey)}
    sections = records()
    checked = 0
    for key, beds in sources(case).items():
        if sections[key]["SectionCompleteness"] != "complete":
            continue
        total = totals[key[1]]
        for coord in ("Lon", "Lat"):
            assert all(Decimal(r[coord]) == Decimal(total[coord]) for r in beds), key
        assert tuple(map(sum, zip(*(endpoints(r) for r in beds)))) == endpoints(total), key
        checked += 1
    assert checked


def test_intact_local_pair_keeps_two_beds_and_no_extra_observations():
    case = next(c for c in CASES if c["slug"] == "soufriere-st-vincent-2021")
    key = "soufriere-st-vincent-2021-phases.csv", "SVG-55"
    assert records()[key]["SectionCompleteness"] == "complete"
    assert sorted((r["Phases"], Decimal(r["Thickness"])) for r in sources(case)[key]) == [
        ("U1", Decimal("10")), ("U2", Decimal("1.5"))]
