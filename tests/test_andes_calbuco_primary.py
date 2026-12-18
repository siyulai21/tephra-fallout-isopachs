"""Keep Calbuco's field and fitting roles distinct across the two releases."""
from collections import Counter
import csv
from io import StringIO
import json
import gzip
import math

from benchmarks import andes_calbuco as old
from benchmarks import andes_calbuco_primary as case
from benchmarks import andes_calbuco_comparison as study
from benchmarks.european_airfall import ROOT, read_csv
from src.empirical_isopach.core.archive import load_inventory
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import dataset_record


def test_replacement_keeps_both_editions_and_swaps_membership():
    for path, content in case.build().items():
        assert path.read_bytes() == content, path
    assert dataset_record(old.INPUT)["file"].endswith(old.INPUT.name)
    assert dataset_record(case.FITTING)["reported_file"].endswith(case.REPORTED.name)
    first, second = [{r["EvidenceID"] for r in read_csv(p)} for p in (old.INPUT, case.REPORTED)]
    assert len(first) == len(second) == 205
    assert second - first == {"V-Cz.18", "V-CAL002"}
    assert first - second == {"V-CAL020", "V-CAL087"}
    before, after = [{r["id"] for r in load_inventory(p)[0]["sites"]} for p in (old.INPUT, case.FITTING)]
    assert len(before) == len(after) == 30
    assert after - before == first - second and before - after == second - first
    assert not after & second
    ledger = {r["id"]: r for r in case.review()}
    assert len(ledger) == 335
    for key in after - before:
        assert "nonprimary" in ledger[key]["review_flag"]
        assert not any(ledger[key][k] for k in ("kind", "value_cm", "upper_cm", "accepted_id"))
    for key in second:
        assert ledger[key]["accepted_id"] == key and not ledger[key]["reading"]


def test_limits_conflicting_units_and_preserved_reports():
    reports = {r["EvidenceID"]: r for r in read_csv(case.REPORTED)}
    fitting = {r["EvidenceID"]: r for r in read_csv(case.FITTING)}
    assert reports.keys() == fitting.keys()
    assert Counter(r["Kind"] for r in reports.values()) == dict(
        measurement=137, lower_limit=7, upper_limit=7, interval=54)
    assert {k: r["Limit_cm"] for k, r in reports.items() if r["Kind"] == "lower_limit"} == {
        "V-Cz.9": "3", "V-Cz.n.a.2": "1", "V-CAL039": "1.5", "V-CAL044": "1",
        "V-CAL028": "0.1", "V-CAL029": "0.1", "V-CAL030": "0.1"}
    assert {k: r["Limit_cm"] for k, r in reports.items() if r["Kind"] == "upper_limit"} == {
        "V-Cz.17": "1", "V-Cz.18": "1", "V-Cz.19": "0.01", "V-Cz.n.a.1": "0.01",
        "V-CAL002": "1", "V-CAL006": "0.1", "V-CAL022": "0.05"}
    for k, r in reports.items():
        fit = fitting[k]
        if r["Kind"] == "lower_limit":
            assert r["Limit_cm"] == fit["Thickness"] == fit["Reported_lower_limit_cm"]
            assert fit["Kind"] == "measurement"
        else:
            assert fit == {**r, "Reported_lower_limit_cm": ""}
    assert reports["V-CAL052"]["Thickness"] == "0.1"
    for k, lo, hi in [("V-CAL093", "1.1", "1.2"), ("V-CAL112", "7", "8"), ("V-CAL032", "0.5", "1")]:
        assert (reports[k]["Lower_cm"], reports[k]["Upper_cm"]) == (lo, hi)
    data, meta = audited_data(case.FITTING)
    assert meta["input_sha256"] == json.loads((case.AUDIT / "provenance.json").read_bytes())["fitting_sha256"]
    assert data.interval.sum() == 54 and data.censored.sum() == 61 and data.reported_minimum.sum() == 7


def test_comparisons_vary_the_intended_records_only():
    arms = {}
    for name, raw in study.scenarios():
        arms[name] = {r["EvidenceID"]: r for r in csv.DictReader(StringIO(raw.decode("utf-8-sig")))}
    assert tuple(arms) == study.ARMS
    for name, expected in study.STEPS.items():
        assert arms[name] == {k: v for k, v in arms["signed"].items() if k not in expected}
    for name, keys in [("feed006", {"V-CAL006"}), ("omit006", {"V-CAL006"}), ("feedmixed", case.MIXED),
                       ("omitmixed", case.MIXED), ("feed093", {"V-CAL093"}), ("omit093", {"V-CAL093"}),
                       ("feed052", {"V-CAL052"}), ("omit032", {"V-CAL032"}), ("dust", case.DUST),
                       ("original112", {"V-CAL112"})]:
        main = arms["primary"]
        assert arms[name].keys() <= main.keys()
        assert {k for k, r in main.items() if arms[name].get(k) != r} == keys
    assert len(study.sites()) == 207


def test_published_source_contrasts_and_common_targets():
    study.verify({p: read_csv(case.AUDIT / p) for p in ("sensitivity.csv", "medians-cm.csv")})
    old_rows = {r["EvidenceID"]: r for r in read_csv(old.INPUT)}
    shared = {r["EvidenceID"] for r in read_csv(case.REPORTED)
              if r["Kind"] == "measurement" and r["EvidenceID"] in old_rows
              and all(r[k] == old_rows[r["EvidenceID"]][k] for k in ("Kind", "Thickness", "Lon", "Lat"))}
    rows = read_csv(case.AUDIT / "matched.csv")
    assert {r["evidence_id"] for r in rows} == shared
    assert len(shared) == len(rows) == 136
    assert [r["evidence_id"] for r in rows if r["old_fold"] != r["primary_fold"]] == ["V-CAL040"]
    assert sum(int(r["old_covered95"]) for r in rows) == 133
    assert sum(int(r["primary_covered95"]) for r in rows) == 134


def test_calbuco_forecasts_and_simulation_ranks_match_the_new_packet():
    # The old control is separately replayable. Recompute the new columns from signed files in a shallow clone.
    release = ROOT / "eruptions/calbuco-2015/results/wrapped-angular-covariance"
    report = json.loads((release / "report.json").read_bytes())
    draws = json.loads((release / "earth-integrals.json").read_bytes())["joint_volume"]["final_draws_km3"]
    pooled = sorted(x for population in draws for x in population)
    ranks = [r for r in read_csv(case.AUDIT / "precision.csv") if r["edition"] == "primary"]
    assert len(ranks) == 3
    for r in ranks:
        assert int(r["draws"]) == len(pooled)
        for side in ("low", "high"):
            assert float(r[side + "_km3"]) == pooled[int(r[side + "_rank"]) - 1]
    table = read_csv(case.AUDIT / "sensitivity.csv")
    main, = [r for r in table if r["arm"] == "primary"]
    assert main["sha256"] == report["input_sha256"]
    assert float(main["median_km3"]) == json.loads((release / "earth-integrals.json").read_bytes())["volumes_km3"][1]
    intervals = read_csv(case.AUDIT / "intervals.csv")
    assert {r["evidence_id"] for r in intervals if not r["primary_delta"]} == {"V-CAL006", "V-CAL052"}
    with gzip.open(release / "heldout.csv.gz", "rt") as stream:
        predicted = {(int(r["row_id"]), r["design"]): float(r["log_score"]) for r in csv.DictReader(stream)}
    records = dict(enumerate(read_csv(case.REPORTED), 2))
    expected = {r["EvidenceID"]: predicted[i, "geographic"] - predicted[i, "distal"] for i, r in records.items()
                if r["Kind"] == "interval" and (i, "distal") in predicted}
    assert {r["evidence_id"]: float(r["primary_delta"]) for r in intervals if r["primary_delta"]} == expected
    assert math.isclose(sum(expected.values()), 3.615239032334)
