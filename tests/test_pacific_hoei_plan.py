from collections import Counter
from hashlib import sha256
import json

import pytest

from benchmarks import pacific_hoei_folds as folds
from benchmarks import pacific_hoei_variants as study
from benchmarks.european_airfall import read_csv


def numeric(blob, *, vent=True):
    fields = ["Lon", "Lat", "Thickness", "Limit_cm"]
    if vent:
        fields.extend(["Vent Lon", "Vent Lat"])
    return tuple(sorted((r["Kind"], *(float(r[k]) if r[k] else None for k in fields))
                        for r in folds.decoded(blob).values()))


@pytest.fixture(scope="module")
def inputs():
    ledger, symbols = study.inputs()
    plans = study.specifications(ledger, symbols)
    blobs = study.render(plans, ledger, symbols)
    return folds.Survey(ledger, plans, blobs), blobs


def test_plan_replay_and_non_equivalence(inputs):
    survey, files = inputs
    metadata, blobs = study.build()
    for path, payload in metadata.items():
        assert payload == path.read_bytes()
    assert blobs == files and len(files) == 129
    plans = json.loads(metadata[study.OUT/"alternatives.json"])
    arrays = set()
    for k, b in files.items():
        tab = folds.decoded(b)
        arrays.add(numeric(b))
        assert plans[k]["fitting_sha256"] == sha256(b).hexdigest()
        assert plans[k]["n"] == len(tab)
        assert plans[k]["mode"] == "crosswind-polar"
    assert len(arrays) == len(plans)
    assert len({numeric(b, vent=False) for b in files.values()}) == 123
    assert files["candidate"] == study.FIT.read_bytes() and files["release"] == study.RELEASE.read_bytes()
    assert set(survey.main)-set(survey.surveys["core"]) == set(study.FOREST+study.BROAD)
    split = survey.surveys["split-only"]
    assert len(split) == 37 and not any(key.startswith("MY84") for key in split)
    assert {k for k in split if k.startswith("GS732")} == set(study.DIRECT_DARK)


def test_control_values_and_geographic_identity(inputs):
    survey, files = inputs
    raw = folds.decoded(files["position-original"])
    block = folds.decoded(files["position-block"])
    for key, row in survey.main.items():
        if key.startswith("MY84-B"):
            before = survey.ledger[key]
            assert folds.point(raw[key]) == (float(before["original_lon"]), float(before["original_lat"]))
            assert raw[key]["Thickness"] == block[key]["Thickness"] == row["Thickness"]
        else:
            assert row == raw[key] == block[key]
    assert folds.decoded(files["hong-literal"])["HO-A-072"]["Thickness"] == "0.02"
    assert folds.decoded(files["b067-at-mk1"])["HO-A-062"]["Thickness"] == "50"
    assert "HO-A-062" not in folds.decoded(files["b067-for-mk1"])
    assert folds.decoded(files["b067-for-mk1"])["MY84-B067"]["Thickness"] == "50"
    assert set(folds.decoded(files["restore-three"]))-set(survey.main) == {
        "HO-A-040", "HO-A-060", "MK85-MK5"}
    caps = {k: {q["EvidenceID"]:q["Limit_cm"] for q in folds.decoded(b).values() if q["Kind"] == "upper_limit"}
            for k, b in files.items()}
    assert {k: v for k, v in caps.items() if v} == {
        "ceiling-mixed": {"GS732-011202-1": "4", "GS732-011202-2": "2"},
        "ceiling-whole": {"GS732-200329-2": "78"}, "ceiling-yubune": {"YB19-TR17": "9"},
        "ceiling-midono": {"NK86-fit": "14"}}


def test_paired_design_replays_identical_holdouts(inputs):
    survey, cases = inputs
    metadata, blobs = folds.build()
    for path, payload in metadata.items():
        assert payload == path.read_bytes()
    assert len(blobs) == 40
    all_inputs = [*cases.values(), *(train for train, _ in blobs.values())]
    assert len({numeric(b) for b in all_inputs}) == 169
    assert len({numeric(b, vent=False) for b in all_inputs}) == 157
    details = read_csv(study.OUT/"folds.csv")
    assert len(set(q["training_sha256"] for q in details)) == 40
    assert all(not q["failed_registration"] for q in details)
    for panel in folds.PANELS:
        tests = []
        for d in ["geographic-0", "geographic-1", "geographic-2", "geographic-3", "distal", "gsj"]:
            if (d, panel) not in blobs:
                continue
            tr, te = [folds.decoded(v) for v in blobs[d, panel]]
            if d.startswith("geographic"):
                tests.extend(te)
            elif d == "gsj":
                assert set(te) == survey.fields and not set(tr)&survey.fields
            elif d == "distal":
                assert set(te) == {"HO-A-070", "HO-A-076"}
            assert not set(tr) & set(te)
            assert all(folds.point(t) == folds.point(survey.main[k]) and
                       t["Thickness"] == survey.main[k]["Thickness"] for k, t in te.items())
            for k, row in tr.items():
                for other in te.values():
                    gap = folds.distance(folds.point(row), folds.point(other))
                    assert gap > 350
                    if k.startswith("MY84-R"):
                        assert gap > 6000
                    if k.startswith(("MY84-B", "GS732")) or d == "gsj":
                        assert gap > 1500
        assert Counter(tests) == Counter(survey.match)
        assert len({survey.groups[k] for k in tests}) == 59


def test_held_labels_and_full_registration_cannot_set_training_positions(inputs):
    survey, _ = inputs
    for design, targets, allowed, withheld in survey.folds():
        reference = survey.prepare(design, targets, allowed, withheld, "candidate")
        labels = {k: survey.kml[k]["A"] for k in set(survey.kml)-allowed}
        positions = {k: r["longitude"] for k, r in survey.ledger.items() if k.startswith("MY84-B")}
        try:
            for k in labels:
                survey.kml[k]["A"] = "900kg/m^2"
            for k in positions:
                survey.ledger[k]["longitude"] = "130"
            altered = survey.prepare(design, targets, allowed, withheld, "candidate")
            assert reference == altered
        finally:
            for k, v in labels.items():
                survey.kml[k]["A"] = v
            for k, v in positions.items():
                survey.ledger[k]["longitude"] = v
