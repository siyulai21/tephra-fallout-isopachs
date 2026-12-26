"""Keep source replay coverage explicit and stale evidence visible after restarts."""

import csv

import pytest

from benchmarks.research_status import (
    atlas_files, check_extent, check_files, check_rows, check_sources, check_summary, digest, status,
)
from benchmarks.verify_sources import CHECKS, SENSITIVITY, plan, validate
from benchmarks.wrapped_angular import wrapped_records
from src.empirical_isopach.core.catalog import datasets


def test_external_document_check_distinguishes_absence_from_corruption(tmp_path, capsys):
    from benchmarks.source_documents import check_document

    document = tmp_path / "original.pdf"
    document.write_bytes(b"reference")
    expected = digest(document)
    assert check_document(document, expected)
    document.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source edition changed"):
        check_document(document, expected)
    assert not check_document(tmp_path / "other.pdf", expected)
    assert "Original bytes not verified live" in capsys.readouterr().out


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


@pytest.mark.parametrize("case", ["toya", "aso-4", "tajogaite-2021", "hudson-1991"])
def test_source_replay_restores_artifacts_once_only_for_checks_using_a_posterior(monkeypatch, case):
    from subprocess import CompletedProcess

    from benchmarks import verify_sources
    from scripts import release_artifacts, wrapped_archive

    events = []

    def run(command, cwd):
        events.append(command[2])
        return CompletedProcess(command, 0)

    monkeypatch.setattr(verify_sources.subprocess, "run", run)
    def restore(*, comparisons):
        assert comparisons == (case != "tajogaite-2021")
        events.append("archive")

    monkeypatch.setattr(wrapped_archive, "restore", restore)
    monkeypatch.setattr(release_artifacts, "ensure_artifacts", lambda: events.append("restore"))
    argv = ["verify_sources", "--case", case]
    monkeypatch.setattr(verify_sources.sys, "argv", [*argv, "--list"])
    verify_sources.main()
    assert events == []
    monkeypatch.setattr(verify_sources.sys, "argv", argv)
    verify_sources.main()
    expected = [] if case == "hudson-1991" else ["restore"]
    assert events == ["archive"] + expected + [check.argv()[2] for check in plan(datasets(), [case])]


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


def test_catalogue_status_includes_warnings_without_hiding_checked_cases(published_artifacts):
    records = datasets()
    result = status(records)
    assert not result["errors"]
    archived = sorted(wrapped_records(records), key=lambda r: r["slug"])
    for row, record in zip(result["cases"], archived, strict=True):
        assert row["slug"] == record["slug"]
        if row["slug"] == "calbuco-2015":
            assert row["sites"] == 205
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
    dict(thin_fraction=.5), dict(thin_km3="NaN"), dict(thin_between_km3=1.5),
    dict(thin_inside_hull_km3=-1, thin_between_km3=4),
    dict(thin_beyond_farthest_fraction=.21, thin_beyond_farthest_km3=2.1, thin_between_km3=.9),
    dict(area_ge_1cm_km2=700000), dict(area_ge_1cm_km2=-1), dict(thin_max_change_fraction="nan"),
])
def test_extent_screen_checks_the_denominator_shares_and_nested_regions(change):
    row = dict(grid_km3="10", inside_nearest_fraction="0.15", inside_nearest_km3="1.5",
               beyond_farthest_fraction="0.2", beyond_farthest_km3="2",
               outside_hull_fraction="0.6", outside_hull_km3="6.00000000001",
               outside_measured_hull_fraction="0.7", outside_measured_hull_km3="7",
               thin_fraction=".4", thin_km3="4", thin_inside_hull_km3="1", thin_between_km3="2",
               thin_beyond_farthest_fraction=".1", thin_beyond_farthest_km3="1",
               area_ge_1cm_km2="150000", thin_max_change_fraction="2e-6")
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
    (tmp_path / "comparisons/wrapped-volumes.csv").write_text(
        "eruption\n" + "".join(r["slug"] + "\n" for r in wrapped_records(datasets()))
    )
    report = status(datasets(), tmp_path, verify=True)
    assert not report["cases"] and list(report["errors"]) == ["extent"]


def test_archive_drift_is_a_case_error_even_in_the_fast_reader(monkeypatch, published_artifacts):
    from benchmarks import research_status

    records = datasets()
    archived = wrapped_records(records)
    changed = next(r for r in archived if r.get("archive_evidence"))
    path = research_status.ROOT / "data" / changed["archive_evidence"]
    monkeypatch.setattr(research_status, "digest", lambda p: "a" * 64 if p == path else digest(p))
    report = status(records)
    assert list(report["errors"]) == [changed["slug"]]
    assert "inventory" in report["errors"][changed["slug"]]
    assert len(report["cases"]) + 1 == len(archived)


@pytest.mark.parametrize("change", ["reorder", "substitute", "lost panel", "repeat", "swap", "true", "index"])
def test_station_counts_cannot_hide_a_missing_or_misplaced_row(tmp_path, change):
    a = dict(file="detail-01.png", input_rows=[3, 7])
    b = dict(file="detail-02.png", input_rows=[1])
    obs = dict(n_rows=3, details=[a, b])
    fit = dict(fit=dict(training_rows=[7, 1, 3]), observations=dict(sites=3))
    laws = dict(training_rows=[7, 1, 3])
    extent = dict(sites="3")
    index = tmp_path / "sites.csv"
    index.write_text("input_row,panel\n1,2\n7,1\n3,1\n")
    check_rows(tmp_path, obs, fit, laws, extent)
    if change == "reorder":
        laws["training_rows"].reverse()
    elif change == "substitute":
        laws["training_rows"][0] = 4
    elif change == "lost panel":
        obs["details"].pop()
    elif change == "repeat":
        b["input_rows"] = [7]
    elif change == "swap":
        a["input_rows"], b["input_rows"] = b["input_rows"], a["input_rows"]
    elif change == "true":
        laws["training_rows"][1] = True
    else:
        index.write_text("input_row,panel\n1,2\n7,1\n7,1\n")
    with pytest.raises(ValueError):
        check_rows(tmp_path, obs, fit, laws, extent)


def test_archived_fit_and_atlas_use_their_own_input_rows(tmp_path):
    obs = dict(n_rows=3, details=[dict(file="detail-01.png", input_rows=[3, 2, 4])])
    fit = dict(fit=dict(training_rows=[3, 2]), observations=dict(sites=2))
    laws = dict(training_rows=[3, 2])
    extent = dict(sites="2")
    index = tmp_path / "sites.csv"
    index.write_text("input_row,panel,evidence_id\n3,1,B\n2,1,A\n4,1,C\n")

    def check(current, archived=None):
        editions = (archived or {2: "B", 3: "D"}, dict(enumerate(current, 2)))
        check_rows(tmp_path, obs, fit, laws, extent, editions=editions)

    check(["A", "B", "C"])
    with pytest.raises(ValueError):
        check(["A", "B", "C"], {2: "B", 4: "D"})
    for changed in (["A", "C", "B"], ["A", "B", "B"], ["A", "B", "D"], ["A", "B"]):
        with pytest.raises(ValueError):
            check(changed)
    obs["details"][0]["input_rows"].pop()
    with pytest.raises(ValueError):
        check(["A", "B", "C"])


@pytest.mark.parametrize("failure", [
    "swapped", "no rows", "wrong case", "silent warning", "wrong volume", "hash",
    "wrong target", "wrong audit", "wrong map", "different scopes", "missing scope",
])
def test_volume_summary_must_match_the_case_catalogue_and_receipts(tmp_path, failure):
    record = dict(slug="case", presentation=dict(target="Opening fall, Unit A"))
    deposit = dict(integration_passed=True, thickness_band=dict(passed=True, volumes_km3=[2.0, 3.0, 5.0]),
                   presentation=record["presentation"].copy())
    report = dict(observations=dict(sites=3), input_sha256="a" * 64,
                  conditional_interval95_km3=[1.0, 6.0], draw_checks_passed=False,
                  validation=dict(geographic=dict(all_folds_passed=True)))
    row = dict(eruption="case", observations="3", input_sha256=report["input_sha256"],
               median_map_km3="3", q25_map_km3="2", q75_map_km3="5",
               draw_lower95_km3="1", draw_upper95_km3="6", map_numerics_passed="True",
               draw_numerics_passed="False", all_geographic_folds_passed="True",
               geographic_measured_coverage95="1", mapped_fallout="Opening fall, Unit A",
               source_audit_pending="True")
    catalogue = dict(row, geographic_measured_coverage95="1.0")
    path = tmp_path / "wrapped-volumes.csv"

    def write():
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)

    write()
    check_summary(record, tmp_path, catalogue, report, deposit)
    if failure == "no rows":
        path.write_text(",".join(row) + "\n")
    elif failure == "swapped":
        catalogue["median_map_km3"] = "6"
    elif failure == "wrong map":
        deposit["presentation"]["target"] = "Full eruption"
    elif failure == "different scopes":
        catalogue["mapped_fallout"] = "Late fall"
    elif failure == "missing scope":
        del row["mapped_fallout"], catalogue["mapped_fallout"]
        write()
    else:
        field, value = {
            "wrong case": ("eruption", "another"),
            "silent warning": ("draw_numerics_passed", "True"),
            "wrong volume": ("q25_map_km3", "0.2"),
            "hash": ("input_sha256", "b" * 64),
            "wrong target": ("mapped_fallout", "Full eruption"),
            "wrong audit": ("source_audit_pending", "False"),
        }[failure]
        row[field] = catalogue[field] = value
        write()
    with pytest.raises(ValueError):
        check_summary(record, tmp_path, catalogue, report, deposit)
