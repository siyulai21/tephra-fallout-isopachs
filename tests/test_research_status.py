"""Keep source replay coverage explicit and stale evidence visible after restarts."""

import pytest

from benchmarks.research_status import atlas_files, check_extent, check_files, check_sources, digest, status
from benchmarks.verify_sources import CHECKS, SENSITIVITY, plan, validate
from src.empirical_isopach.core.catalog import datasets


def test_source_plan_covers_registered_editions_and_all_modules_exist():
    records = datasets()
    slugs = validate(records)
    assert len(slugs) == len(records)
    from importlib.util import find_spec
    for check in plan(records):
        assert find_spec(check.argv()[2]) is not None
    commands = [c.command for c in (*CHECKS, *SENSITIVITY)]
    assert len(commands) == len(set(commands))
    with pytest.raises(ValueError, match="Missing"):
        validate([*records, dict(slug="unreviewed", audit="pending")])
    with pytest.raises(ValueError, match="Unregistered"):
        list(plan(records, ["unreviewed"]))


def test_case_plan_keeps_shared_checks():
    commands = [c.command for c in plan(datasets(), ["hudson-1991", "mocho-enco"])]
    assert commands[1] == "principal_input_figures --verify hudson-1991 mocho-enco"
    assert commands.count("wrapped_angular.survey_sensitivity --verify") == 1
    assert "hudson_airfall --verify" in commands
    assert "mocho_airfall --verify" in commands
    assert "verify_btm_two_phase" not in commands


def test_recovery_detects_damaged_receipts_and_missing_files(tmp_path):
    member = tmp_path / "forecast"
    member.write_bytes(b"validated")
    hashes = {member.name: digest(member)}
    check_files(tmp_path, hashes, verify=True)
    member.write_bytes(b"changed")
    check_files(tmp_path, hashes, verify=False)
    with pytest.raises(ValueError, match="changed"):
        check_files(tmp_path, hashes, verify=True)
    with pytest.raises(ValueError, match="Missing"):
        check_files(tmp_path, {"missing": "0"}, verify=False)
    with pytest.raises(ValueError, match="outside"):
        check_files(tmp_path, {"../wrong": "0"}, verify=False)


def test_catalogue_status_includes_warnings_without_hiding_checked_cases():
    records = datasets()
    result = status(records)
    assert not result["errors"]
    for row, record in zip(result["cases"], sorted(records, key=lambda r: r["slug"]), strict=True):
        assert row["slug"] == record["slug"]
        assert ("source audit pending" in row["warnings"]) == ("audit" not in record)
        assert (row["inventory_sha256"] is not None) == ("archive_evidence" in record)
        assert 0 <= row["beyond_farthest"] <= row["outside_hull"] + 1e-9


def test_davis_check_runs_with_the_full_case_and_respects_case_selection():
    records = datasets()
    case = "mount-st-helens-1980"
    for selected in (None, [case], [case, "hudson-1991"]):
        checks = [c for c in plan(records, selected) if c.command.split()[0] == "helens_davis"]
        assert len(checks) == 1
        assert checks[0].command == "helens_davis"  # Full plate check, no optional originals or writes.
        assert checks[0].cases == (case,)
    assert all(c.command != "helens_davis" for c in plan(records, ["hudson-1991"]))


def _sources(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    record = dict(file="fit.csv", archive_evidence="stations.json")
    stations = data / "stations.json"
    stations.write_text('{"sites":[{"id":"s","latitude":34}],"scenarios":[]}')
    (data / "fit.csv").write_text("test")
    (data / "row.csv").write_text("section")
    obs = dict(input="data/fit.csv", input_sha256=digest(data / "fit.csv"),
               row_sources="data/row.csv", row_sources_sha256=digest(data / "row.csv"))
    return record, data, obs, dict(inventory_sha256=digest(stations))


@pytest.mark.parametrize("alter", ["position", "reformat", "missing", "deregister", "identity", "probe",
                                   "ledger", "lost report", "lost audit", "another file", "redirect"])
def test_archive_and_atlas_sources_are_bound_to_both_receipts(tmp_path, alter):
    record, data, obs, identity = _sources(tmp_path)
    probe = identity.copy()
    stations = data / record["archive_evidence"]
    assert check_sources(record, data, obs, identity, probe) == digest(stations)
    if alter == "position":
        stations.write_text(stations.read_text().replace("34", "35"))
    elif alter == "reformat":
        stations.write_text(stations.read_text() + "\n")
    elif alter == "missing":
        record["archive_evidence"] = "absent.json"
    elif alter == "deregister":
        del record["archive_evidence"]
    elif alter == "identity":
        identity["inventory_sha256"] = None
    elif alter == "probe":
        probe["inventory_sha256"] = None
    elif alter == "ledger":
        (data / "row.csv").write_text("corrected")
    elif alter == "lost report":
        obs["reported_input_sha256"] = obs["input_sha256"]
    elif alter == "lost audit":
        obs["audit"] = "data/current.json"
    elif alter == "another file":
        obs["input"] = "data/other.csv"
    else:
        (data / "second").symlink_to(data, target_is_directory=True)
        record["archive_evidence"] = "second/stations.json"
    with pytest.raises((ValueError, OSError)):
        check_sources(record, data, obs, identity, probe)


def test_no_inventory_requires_both_receipts_to_say_so(tmp_path):
    record, data, obs, _ = _sources(tmp_path)
    del record["archive_evidence"]
    empty = dict(inventory_sha256=None)
    assert check_sources(record, data, obs, empty, empty) is None
    with pytest.raises(KeyError):
        check_sources(record, data, obs, empty, {})


def test_receipt_must_cover_every_declared_plate():
    plates = ["overview.png", "sites.csv", "README.md", "detail.png", "index.png", "near.png", "basin.png"]
    obs = dict(details=[dict(file="detail.png")], catchment_indexes=[dict(file="basin.png")],
               regional_index=dict(file="index.png", near_vent=dict(file="near.png")),
               files_sha256=dict.fromkeys(plates, "0" * 64))
    atlas_files(obs)
    for name in plates:
        hashes = obs["files_sha256"].copy()
        del hashes[name]
        with pytest.raises(ValueError, match="plate"):
            atlas_files(dict(obs, files_sha256=hashes))


@pytest.mark.parametrize("change", [
    dict(grid_km3="NaN"), dict(grid_km3=0), dict(grid_km3="inf"), dict(grid_km3=11),
    dict(outside_hull_fraction="nan"), dict(outside_hull_fraction=60),
    dict(outside_hull_fraction=0.55), dict(outside_hull_km3=5),
    dict(outside_hull_fraction=0.9, outside_hull_km3=9),
    dict(beyond_farthest_fraction=0.61, beyond_farthest_km3=6.1),
    dict(inside_nearest_fraction=0.9, inside_nearest_km3=9),
    dict(inside_nearest_fraction=-0.1, inside_nearest_km3=-1),
    dict(outside_measured_hull_fraction=1.01, outside_measured_hull_km3=10.1),
])
def test_extent_screen_checks_the_denominator_shares_and_nested_regions(change):
    row = dict(grid_km3="10", inside_nearest_fraction="0.15", inside_nearest_km3="1.5",
               beyond_farthest_fraction="0.2", beyond_farthest_km3="2",
               outside_hull_fraction="0.6", outside_hull_km3="6.00000000001",
               outside_measured_hull_fraction="0.7", outside_measured_hull_km3="7")
    deposit = dict(median_map_volume_km3=10.0)
    assert check_extent(row, deposit) == (0.6, 0.2)
    with pytest.raises(ValueError):
        check_extent(row | change, deposit)


@pytest.mark.parametrize("body", [
    "", "case,area\nx,1\n", "eruption,area,area\nx,1,2\n",
    "eruption,area\nx,1\nx,2\n", "eruption,area\nx,1,2\n", "eruption,area\nx\n",
])
def test_bad_survey_structure_cannot_report_consistent_cases(tmp_path, body):
    (tmp_path / "comparisons").mkdir()
    (tmp_path / "comparisons/survey-extent.csv").write_text(body)
    report = status(datasets(), tmp_path, verify=True)
    assert not report["cases"] and list(report["errors"]) == ["extent"]


def test_archive_drift_is_a_case_error_even_in_the_fast_reader(monkeypatch):
    from benchmarks import research_status

    records = datasets()
    changed = next(r for r in records if r.get("archive_evidence"))
    path = research_status.ROOT / "data" / changed["archive_evidence"]
    monkeypatch.setattr(research_status, "digest", lambda p: "a" * 64 if p == path else digest(p))
    report = status(records)
    assert list(report["errors"]) == [changed["slug"]]
    assert "inventory" in report["errors"][changed["slug"]]
    assert len(report["cases"]) + 1 == len(records)
