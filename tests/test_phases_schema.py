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
TABLES = {c["slug"]: c for c in CASES if "phases_file" in c}
HEADER = (ROOT / "templates/phases.csv").read_text(encoding="utf-8").strip().split(",")
QUALIFIERS = {"measurement": "complete", "interval": "range",
              "upper_limit": "upper_limit", "lower_limit": "minimum"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sections(slug):
    groups = defaultdict(list)
    rows = read(DATA / TABLES[slug]["phases_file"])
    assert rows and list(rows[0]) == HEADER
    for row in rows:
        groups[row["SectionID"]].append(row)
    return groups


def test_phase_template_and_registration():
    assert HEADER.count("SectionCompleteness") == 1
    assert HEADER[HEADER.index("ThicknessCompleteness") + 1] == "SectionCompleteness"
    paths = [DATA / c["phases_file"] for c in TABLES.values()]
    assert len(set(paths)) == len(paths)
    assert set(paths) == set((DATA / "inputs").glob("*-phases.csv"))


@pytest.mark.parametrize("slug", sorted(TABLES))
def test_registered_sections(slug):
    groups = sections(slug)
    seen = set()
    for key, beds in groups.items():
        assert key.strip()
        assert len({(Decimal(r["Lon"]), Decimal(r["Lat"])) for r in beds}) == 1, key
        coverage = beds[0]["SectionCompleteness"]
        assert coverage in {"complete", "partial", "unknown"}, key
        units = set()
        for row in beds:
            assert row["SectionCompleteness"] == coverage, key
            evidence = row["EvidenceID"]
            assert evidence.strip() and evidence not in seen, evidence
            seen.add(evidence)
            assert row["ThicknessCompleteness"] == QUALIFIERS[row["Kind"]], evidence
            if row["Kind"] == "measurement":
                assert Decimal(row["Thickness"]) > 0, evidence
            if row["SequenceScope"] == "cumulative_all" or row["Phases"] == "ALL":
                assert len(beds) == 1, key
            # Uncorrelated beds can share the label "undifferentiated".
            if coverage == "complete" and row["Phases"] != "undifferentiated":
                named = set(row["Phases"].replace("|", "+").split("+"))
                assert units.isdisjoint(named), key
                units.update(named)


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
    case = TABLES[slug]
    survey = DATA / case.get("expanded_survey", case)["reported_file"]
    totals = {r["EvidenceID"]: r for r in read(survey)}
    checked = 0
    for key, beds in sections(slug).items():
        if beds[0]["SectionCompleteness"] != "complete":
            continue
        total = totals[key]
        for coord in ("Lon", "Lat"):
            assert all(Decimal(r[coord]) == Decimal(total[coord]) for r in beds), key
        assert tuple(map(sum, zip(*(endpoints(r) for r in beds)))) == endpoints(total), key
        checked += 1
    assert checked


def test_intact_local_pair_keeps_two_beds_and_no_extra_observations():
    beds = sections("soufriere-st-vincent-2021")["SVG-55"]
    assert {r["SectionCompleteness"] for r in beds} == {"complete"}
    assert sorted((r["Phases"], Decimal(r["Thickness"])) for r in beds) == [
        ("U1", Decimal("10")), ("U2", Decimal("1.5"))]
