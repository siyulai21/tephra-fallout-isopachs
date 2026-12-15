"""Keep source replay coverage explicit and stale evidence visible after restarts."""

import pytest

from benchmarks.research_status import check_files, digest, status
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
