"""Verify every registered source-to-fit translation, optionally refreshing the declared fitting files."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import data_directory, datasets
from src.empirical_isopach.core.fitting import POLICY, fitting_bytes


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


def component_register(record, audit, rows):
    """Reconcile disjoint beds with the source log, preserving section and order."""
    path = data_directory() / record["phases_file"]
    assert sha256(path.read_bytes()).hexdigest() == audit["files"][record["phases_file"]]
    with path.open(encoding="utf-8", newline="") as f:
        phases = list(csv.DictReader(f))
    assert len({p["EvidenceID"] for p in phases}) == len(phases)
    assert Counter(p["Kind"] for p in phases) == audit["bed_sums"]["phase_events"]
    sections = defaultdict(list)
    for phase in phases:
        sections[phase["SectionID"]].append(phase)
    # A separate section can share the fitted locality proxy. Check its
    # components independently without adding a second fitted observation.
    extra = audit["bed_sums"].get("phase_only_sections", [])
    fitted = {(r["Lon"], r["Lat"]) for r in rows}
    for other in extra:
        assert (other["Lon"], other["Lat"]) in fitted
        assert reading(other) == sum_beds(other["Beds_cm"])
    registered = rows + extra
    assert len(sections) == len(registered)
    assert sections.keys() == {r["EvidenceID"] for r in registered}
    for row in registered:
        key = row["EvidenceID"]
        parts = sections[key]
        beds = row["Beds_cm"].split("+")
        for number, (part, bed) in enumerate(zip(parts, beds, strict=True), 1):
            assert part["EvidenceID"] == (f"{key}-B{number:02d}" if bed else key)
            assert all(part[k] == row[k] for k in ("Site", "Lon", "Lat", "Vent Lon", "Vent Lat"))
            assert part["Reference"].startswith(row["Reference"])
            assert reading(part) == (sum_beds(bed) if bed else reading(row)), key
            assert part["ThicknessCompleteness"] == {
                "measurement": "complete", "interval": "range", "lower_limit": "minimum",
                "upper_limit": "upper_limit",
            }[part["Kind"]]
        if len(parts) > 1:
            scopes = {p["SequenceScope"] for p in parts}
            if "single_phase" in scopes:
                # A dated bed can sit above older, individually undated beds.
                used = set()
                for p in parts:
                    if p["Phases"] == "undifferentiated":
                        assert (p["SequenceScope"], p["PhaseAttribution"]) == ("phase_subset", "unknown")
                        continue
                    # Some logs give one joint thickness for several interbeds.
                    labels = p["Phases"].split("+")
                    assert p["SequenceScope"] == ("single_phase" if len(labels) == 1 else "phase_subset")
                    assert p["PhaseAttribution"] == "certain"
                    for label in labels:
                        assert label not in {"ALL", "undifferentiated"} and label not in used
                        assert re.fullmatch(r"[^+|\s]+", label)
                        used.add(label)
            else:
                assert scopes == {"phase_subset"}


def reading(row):
    names = ("Thickness", "Limit_cm", "Lower_cm", "Upper_cm")
    return row["Kind"], *(Decimal(row[k]) if row[k] else None for k in names)


def verify_bed_sums(record):
    """Replay complete and partial sections before translating the reported table."""
    root = data_directory()
    audit = json.loads((root / record["audit"]).read_bytes())
    if "bed_sums" not in audit:
        raise ValueError(f"No bed arithmetic registered for {record['slug']}")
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
    component_register(record, audit, rows)
    count = 0
    for row in rows:
        if not row["Beds_cm"]:
            continue
        key = row["EvidenceID"]
        expected = sum_beds(row["Beds_cm"], key in incomplete)
        actual = reading(row)
        assert actual == expected, (key, actual, expected)
        count += 1 + row["Beds_cm"].count("+")
    assert count == rules["components"]
    print(f"{record['slug']}: verified {count} beds and {len(rows)} reported constraints")


def verify_phase_sums(record):
    """Replay disjoint unit readings, including ceilings on only part of a section."""
    root = data_directory()
    audit = json.loads((root / record["audit"]).read_bytes())

    def load(field):
        path = root / record[field]
        assert sha256(path.read_bytes()).hexdigest() == audit["files"][record[field]]
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    rows = load("reported_file")
    phases = load("phases_file")
    assert len({r["EvidenceID"] for r in phases}) == len(phases)
    sections = defaultdict(list)
    for phase in phases:
        sections[phase["SectionID"]].append(phase)
    totals = {r["EvidenceID"]: r for r in rows}
    assert len(totals) == len(rows) == audit["rows_fitted"]
    assert Counter(r["Kind"] for r in rows) == audit["reported_events"]
    assert totals.keys() <= sections.keys()
    # Separate logs at a shared site proxy have their own section sums.
    # Only the representative enters the survey at that coordinate.
    additional = audit.get("additional_sections", {})
    assert additional.keys() <= sections.keys() - totals.keys()
    # A mapped unit can have uncertain correlation with the eruption.
    ambiguous = set(audit.get("ambiguous_single_phase_sections", []))
    assert ambiguous <= sections.keys()
    assert all(len(sections[key]) == 1 and sections[key][0]["SequenceScope"] == "single_phase"
               for key in ambiguous)
    units = set(audit.get("phase_units", []))
    uncertain = set(audit.get("ambiguous_phase_rows", []))
    assert uncertain <= {p["EvidenceID"] for p in phases if p["PhaseAttribution"] == "ambiguous"}
    for key, beds in sections.items():
        used = set()
        complete = beds[0]["SectionCompleteness"]
        assert complete in {"complete", "partial"} and key
        assert len({b["Phases"] for b in beds}) == len(beds)
        low = high = Decimal(0)
        for bed in beds:
            assert bed["SectionCompleteness"] == complete
            if bed["Phases"] == "ALL":
                assert len(beds) == 1 and bed["SequenceScope"] == "cumulative_all"
                assert bed["PhaseAttribution"] == "certain"
            elif bed["Phases"] == "undifferentiated":
                assert len(beds) == 1 and bed["SequenceScope"] == "undifferentiated_distal"
                assert bed["PhaseAttribution"] in {"ambiguous", "unknown"}
            else:
                # A pumice package can be resolved at one outcrop and lumped elsewhere.
                parts = bed["Phases"].split("+")
                assert all(re.fullmatch(r"[^+|\s]+", p) for p in parts)
                assert len(parts) == len(set(parts)) and used.isdisjoint(parts)
                used.update(parts)
                if units or len(parts) > 1:
                    assert used <= units and used.isdisjoint({"ALL", "undifferentiated"})
                assert bed["SequenceScope"] == ("phase_subset" if len(parts) > 1 else "single_phase")
                tentative = key in ambiguous or bed["EvidenceID"] in uncertain
                assert bed["PhaseAttribution"] == ("ambiguous" if tentative else "certain")
            assert all(bed[k] == totals.get(key, beds[0])[k] for k in ("Site", "Lon", "Lat", "Vent Lon", "Vent Lat"))
            kind, value, limit, left, right = reading(bed)
            if kind == "measurement":
                assert value > 0
                low += value
                high += value
            elif kind == "interval":
                assert 0 < left < right
                low += left
                high += right
            elif kind == "upper_limit":
                assert limit > 0
                high += limit
            else:
                assert kind == "lower_limit" and limit > 0 and complete == "partial"
                low += limit
        if complete == "partial":
            if not low:
                # A cap on just a subset gives no ceiling for the eruption.
                assert key not in totals
                continue
            expected = "lower_limit", None, low, None, None
        elif not low:
            expected = "upper_limit", None, high, None, None
        elif low < high:
            expected = "interval", None, None, low, high
        else:
            expected = "measurement", low, None, None, None
        if key in additional:
            site = additional[key]
            representative = totals[site["representative"]]
            assert all(beds[0][k] == representative[k] for k in ("Lon", "Lat", "Vent Lon", "Vent Lat"))
            if site["kind"] == "interval":
                left, right = Decimal(str(site["lower_cm"])), Decimal(str(site["upper_cm"]))
                assert 0 < left < right
                assert expected == ("interval", None, None, left, right), key
            else:
                assert site["kind"] in {"measurement", "lower_limit"}
                assert expected == sum_beds(site["cm"], incomplete=site["kind"] == "lower_limit"), key
        else:
            assert reading(totals[key]) == expected, key
    print(f"{record['slug']}: verified {len(phases)} units, {len(sections)} sections and {len(totals)} totals")


def verify_direct_sections(record):
    """Reconcile one reported observation per section, with no summation across sites."""
    root = data_directory()
    audit = json.loads((root / record["audit"]).read_bytes())

    def read_rows(field):
        path = root / record[field]
        assert sha256(path.read_bytes()).hexdigest() == audit["files"][record[field]]
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    rows = read_rows("reported_file")
    phases = read_rows("phases_file")
    by_id = {p["SectionID"]: p for p in phases}
    ids = {r["EvidenceID"] for r in rows}
    assert len(rows) == len(ids) == len(phases) == audit["rows_fitted"]
    assert by_id.keys() == ids and "" not in ids
    assert Counter(r["Kind"] for r in rows) == audit["reported_events"]
    assert len({(float(r["Lon"]), float(r["Lat"])) for r in rows}) == audit["distinct_fitted_coordinates"]
    for row in rows:
        phase = by_id[row["EvidenceID"]]
        assert all(phase[k] == v for k, v in row.items()), row["EvidenceID"]
        assert phase["ThicknessCompleteness"] == {
            "measurement": "complete", "lower_limit": "minimum",
            "upper_limit": "upper_limit", "interval": "range",
        }[row["Kind"]]
        if phase["Phases"] == "undifferentiated":
            assert phase["SequenceScope"] == "undifferentiated_distal"
            assert phase["PhaseAttribution"] in {"ambiguous", "unknown"}
        elif phase["Phases"] == "ALL":
            assert phase["SequenceScope"] == "cumulative_all"
            assert phase["PhaseAttribution"] == "certain"
        else:
            assert phase["Phases"] and phase["SequenceScope"] == "single_phase"
            assert phase["PhaseAttribution"] in {"certain", "ambiguous"}
    print(f"{record['slug']}: verified {len(rows)} direct section records")


def verify(record, write=False):
    target = record["path"]
    source = data_directory() / record.get("reported_file", record["file"])
    before, original = audited_data(source)
    effective = fitting_bytes(source)
    if source == target and effective != source.read_bytes():
        raise ValueError(f"{record['slug']}: register the reported table and its distinct fitting table")
    if write and source != target and (not target.exists() or target.read_bytes() != effective):
        with NamedTemporaryFile(dir=target.parent, delete=False) as staged:
            staged.write(effective)
        Path(staged.name).replace(target)
    if target.read_bytes() != effective:
        raise ValueError(f"{target.name}: regenerate the fitting table from {source.name}")
    data, meta = audited_data(target)
    ids = np.argsort(data.row_ids)
    restored = data.reported_bounds().subset(ids)
    raw = before.subset(np.argsort(before.row_ids))
    for key in ("xy", "row_ids", "log_value", "lower_censored", "censored", "interval_log_upper", "log_sd"):
        np.testing.assert_array_equal(getattr(raw, key), getattr(restored, key))
    minima = raw.lower_censored & ~raw.interval
    np.testing.assert_array_equal(minima, data.reported_minimum[ids])
    assert not np.any(data.lower_censored & ~data.interval)
    assert meta.get("reported_source_sha256", meta["input_sha256"]) == original["input_sha256"]
    return int(minima.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    records = datasets()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--bed-sums", metavar="SLUG", choices=[r["slug"] for r in records],
                      help="Replay bed arithmetic for a reported table with a bed_sums audit")
    mode.add_argument("--phase-sums", metavar="SLUG", choices=[r["slug"] for r in records],
                      help="Reconcile disjoint phase and package measurements and bounds with local totals")
    mode.add_argument("--direct-sections", metavar="SLUG", choices=[r["slug"] for r in records],
                      help="Replay direct fall and unresolved distal records against the phase register")
    args = parser.parse_args()
    assert json.loads((data_directory() / "datasets.json").read_text())["observation_fitting_policy"]["id"] == POLICY
    if args.phase_sums:
        verify_phase_sums(next(r for r in records if r["slug"] == args.phase_sums))
    elif args.direct_sections:
        verify_direct_sections(next(r for r in records if r["slug"] == args.direct_sections))
    elif args.bed_sums:
        verify_bed_sums(next(r for r in records if r["slug"] == args.bed_sums))
    else:
        for item in records:
            print(item["slug"], verify(item, args.write), "minima encoded as points for signed survey replay")
