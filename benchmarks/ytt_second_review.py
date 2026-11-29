"""Replay the YTT field ledger, compiler crosswalks, published bounds and source-map positions."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.fitting import fitting_bytes

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/audits/YTT/second-review"


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_second_review():
    receipt = json.loads((AUDIT / "provenance.json").read_text())
    for name, signature in receipt["audit_files_sha256"].items():
        assert digest(AUDIT / name) == signature, name
    records = rows(AUDIT / "sites.csv")
    ledger = {r["record_id"]: r for r in records}
    assert len(ledger) == len(records) == receipt["reviewed_records"]
    assert Counter(r["decision"] for r in records) == receipt["decisions"]
    predecessor = rows(AUDIT.parent / "selection_manifest.csv")
    assert {r["record_id"] for r in predecessor} <= ledger.keys()
    assert all(r["field_record"] and r["source"] and r["source_url"] and r["age_basis"] for r in records)
    assert all((not r["representative_id"] or ledger[r["representative_id"]]["decision"] == "principal")
               for r in records)
    crosswalk = rows(AUDIT / "compilation-crosswalk.csv")
    assert Counter(r["source_table"] for r in crosswalk) == receipt["compiler_entries"]
    assert len({(r["source_table"], r["entry"]) for r in crosswalk}) == len(crosswalk)
    for row in crosswalk:
        assert all(i in ledger for i in row["review_ids"].split("|") if i)
        assert row["review_ids"] or ("reference" in row["source_note"].lower())
    park = [r["review_ids"] for r in crosswalk if r["source_table"].startswith("Park et al.")]
    assert len(park) == len(set(park)) == 62
    assert set(park) == {f"T{n:03d}" for n in range(1, 63)}
    principal = receipt["cases"]["principal"]
    source = ROOT / principal["file"]
    fitting = ROOT / receipt["fitting_table"]["file"]
    assert digest(source) == principal["sha256"]
    assert digest(fitting) == receipt["fitting_table"]["sha256"]
    assert fitting.read_bytes() == fitting_bytes(source)
    accepted = {i for i, r in ledger.items() if r["decision"] == "principal"}
    observations = rows(source)
    assert len(accepted) == len(observations) and accepted == {r["EvidenceID"] for r in observations}
    for r in records:
        assert bool(r["kind"]) == (r["decision"] == "principal")
    for row in observations:
        r = ledger[row["EvidenceID"]]
        assert (row["Lat"], row["Lon"], row["Site"]) == (r["latitude"], r["longitude"], r["site"])
        assert row["Kind"] == r["kind"] and row["Thickness"] == r["measurement_cm"]
        for col, kind, endpoint in (("Lower_cm", "lower_limit", "lower_cm"), ("Upper_cm", "upper_limit", "upper_cm")):
            value = row["Limit_cm"] if r["kind"] == kind else row[col]
            assert value == r[endpoint]
    fitted, _ = audited_data(fitting)
    assert sum(fitted.reported_minimum) == principal["n_lower_limits"]
    assert sum(~fitted.censored) == principal["n_measurements"] + principal["n_lower_limits"]
    assert sum(fitted.interval) == principal["n_intervals"]
    assert sum(fitted.censored & ~fitted.lower_censored) == principal["n_upper_limits"]
    old = receipt["previous_release"]
    assert digest(ROOT / "data" / old["file"]) == old["sha256"]
    assert json.loads((ROOT / old["matched_results"] / "report.json").read_text())["input"]["input_sha256"] == old["sha256"]
    for plate in ("haranggaol", "lakshadweep", "piston-core-survey"):
        registration = json.loads((AUDIT / "figures" / f"{plate}.json").read_text())
        matrix = np.asarray(registration["coefficients"])
        assert digest(AUDIT / "figures" / f"{plate}-source.png") == registration["source_crop_sha256"]
        for marker in registration["sites"]:
            evidence = ledger[marker["id"]]
            xy = np.array([*marker["page_pixel"], 1.])
            np.testing.assert_allclose(xy @ matrix, [float(evidence["longitude"]), float(evidence["latitude"])], atol=0.000051, rtol=0)
    survey = json.loads((AUDIT / "figures/piston-core-survey.json").read_text())
    assert len(survey["sites"]) == 39 and len(survey["named_positive_symbols"]) == 15
    assert all(ledger[m["id"]]["decision"] == "inspection" for m in survey["sites"])
    assert all(m["id"] in ledger for m in survey["named_positive_symbols"])
    geography = rows(AUDIT / "geographic-context.csv")
    assert [r["record_id"] for r in geography] == list(ledger)
    assert all(r["nearest_other_bed_id"] in accepted for r in geography if r["nearest_other_bed_id"])
    scenarios = rows(AUDIT / "sensitivity-cases.csv")
    assert all(r["record_id"] in accepted and r["action"] in {"omit", "measurement", "interval"} for r in scenarios)
    all_uppers = {r["record_id"] for r in records if r["kind"] == "upper_limit"}
    assert {r["record_id"] for r in scenarios if r["scenario"] == "omit-conditional-upper"} == all_uppers
    coverage = rows(AUDIT / "sensitivity-coverage.csv")
    assert {r["scenario"] for r in coverage} == {"principal", *(r["scenario"] for r in scenarios)}
    for case in coverage:
        omitted = {r["record_id"] for r in scenarios if r["scenario"] == case["scenario"] and r["action"] == "omit"}
        subset = [r for r in geography if r["record_id"] in accepted - omitted]
        assert len(subset) == int(case["accepted"]) and len(omitted) == int(case["omitted"])
        sectors = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
        counts = Counter(sectors[int((float(r["bearing_deg"]) + 22.5) // 45) % 8] for r in subset)
        assert all(counts[s] == int(case[s]) for s in sectors)
    return len(ledger), len(observations), len(crosswalk)
