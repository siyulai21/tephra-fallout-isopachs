"""Replay the YTT field ledger, compiler crosswalks, published bounds and source-map positions."""
from collections import Counter
import csv
from hashlib import sha256
import json
from math import ceil, isclose
from pathlib import Path
import numpy as np

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import dataset_record
from src.empirical_isopach.core.fitting import fitting_bytes

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/audits/YTT/second-review"


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_malawi_profile(ledger, scenarios):
    wet = rows(AUDIT / "malawi-chorn-counts.csv")
    samples = {r["sample_id"]: r for r in wet}
    assert len(samples) == len(wet) == 32

    def profile_index(sample_ids):
        selected = [samples[i] for i in sample_ids]
        ordered = sorted(selected, key=lambda r: float(r["top_mblf"]))
        for previous, following in zip(ordered, ordered[1:]):
            end = float(previous["top_mblf"]) + float(previous["bin_width_cm"]) / 100
            assert isclose(end, float(following["top_mblf"]), abs_tol=1e-7)
        return sum(float(r["reported_shards_per_g_wet"]) * float(r["bin_width_cm"]) for r in selected)

    target = [r["sample_id"] for r in wet if r["parent_id"] == "M110"]
    reference = [r["sample_id"] for r in wet if r["parent_id"] == "M121"]
    assert len(target) == len(reference) == 10
    assert isclose(profile_index(target), 5954.51)
    assert isclose(profile_index(["M136", "M137"]) / profile_index(target), 0.95, abs_tol=0.0001)
    assert isclose(profile_index(["M110"]), 5296.80)
    extended = profile_index([*target, "M108", "M109", "M111", "M112"])
    assert isclose(extended, 6182.11)
    bed_cm = 0.1  # Chorn Table 4 and Fig. 26, M151
    fine_response = profile_index(reference) / bed_cm
    screen_response = profile_index(["M121"]) / bed_cm
    assert isclose(fine_response, 162842) and isclose(screen_response, 102517)

    site = ledger["T063"]
    assert site["kind"] == "upper_limit" and site["lower_cm"] == site["measurement_cm"] == ""
    ceiling = float(site["upper_cm"])
    assert ceiling == bed_cm
    required_response = extended / ceiling
    assert isclose(required_response / screen_response, 0.6030, abs_tol=0.0001)
    assert isclose(required_response / fine_response, 0.3796, abs_tol=0.0001)
    cases = {r["scenario"]: (r["action"], r["replacement_cm"]) for r in scenarios if r["record_id"] == "T063"}
    weaker_cm = ceil(100 * extended / (0.5 * screen_response)) / 100
    assert cases["Malawi-half-screen-response"] == ("upper_limit", str(weaker_cm))
    assert cases["Malawi-host-capacity"] == ("upper_limit", "2")
    assert cases["omit-Malawi-1C"] == ("omit", "")

    dry = rows(AUDIT / "malawi-yost-core-1c.csv")
    assert [int(r["sample_number"]) for r in dry] == list(range(1, 46))
    for depth, count, expected in [("28.0955", 2, 3349), ("28.0925", 11, 8642), ("28.1165", 5, 9849)]:
        sample = next(r for r in dry if r["depth_mblf"] == depth)
        assert int(sample["volcanic_glass_count"]) == count
        concentration = count * 25000 / (int(sample["microspheres_counted"]) * float(sample["dry_sample_mass_g"]))
        assert round(concentration) == expected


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
    assert any(
        all(edition[key] == old[key] for key in ("file", "sha256", "revision"))
        for edition in dataset_record(fitting)["previous_inputs"]
    )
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
    assert all(r["record_id"] in accepted and r["action"] in {"omit", "measurement", "interval", "upper_limit"} for r in scenarios)
    verify_malawi_profile(ledger, scenarios)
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
