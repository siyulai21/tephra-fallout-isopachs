"""Independent source-roster checks and offline cross-links. Full Git replay is a separate command."""

from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path

import pytest

from benchmarks.wrapped_angular import calibration_lineage as ledger
from benchmarks.wrapped_angular import calibration_lineage_source as sources


BASE = Path(__file__).resolve().parents[1]/"comparisons/wrapped-angular-covariance/calibration"
ROOT = BASE/"lineage"


def records(name):
    with (ROOT/(name+".csv")).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_path_roster_is_flat_and_includes_rendering():
    root = "src/empirical_isopach/"
    for yes in ("core/likelihood.py", "visualization/relief.py", "thickness_area/form.py",
                "assets/wrapped-source-areas.json", "contour_support.py", "assets/relief/a.json",
                "models/wrapped_angular/report.py"):
        assert sources.included(root+yes)
    for no in ("core/more/likelihood.py", "core/likelihood.txt", "Laea.py", "assets/relief/night/image.json",
               "assets/relief/tile.npz", "assets/review.json", "models/alternate.py"):
        assert not sources.included(root+no)
    assert not sources.included("src/Laea.py")


def test_engine_sort_and_independent_manifest():
    a = {"src/empirical_isopach/core/b.py": b"y", "src/Laea.py": b"other",
         "src/empirical_isopach/core/a.py": b"x"}
    expected = sha256(b"empirical_isopach/core/a.pyxempirical_isopach/core/b.pyy").hexdigest()
    first = sources.identities(a)
    assert (first["engine_files"], first["python_files"], first["engine_sha256"]) == (2, 3, expected)
    a["src/Laea.py"] = b"changed"
    second = sources.identities(a)
    assert first["engine_manifest"] == second["engine_manifest"]
    assert first["python_manifest"] != second["python_manifest"]
    a["src/empirical_isopach/assets/relief/surveys.json"] = b"{}"
    third = sources.identities(a)
    assert second["engine_sha256"] != third["engine_sha256"]
    assert second["python_manifest"] == third["python_manifest"]


def test_inference_fails_closed_on_wrong_map_source():
    files = {sources.RELIEF: b"unknown", sources.ASSETS+"iceland-sources.json": b"I",
             sources.ASSETS+"mexico-sources.json": b"M"}
    with pytest.raises(ValueError, match="Wrong source"):
        sources.inferred(files)
    assert len(files) == 3
    with pytest.raises(ValueError, match="recipe"):
        sources.hasher(b"def engine_sha256():\n    return 1\n")


def test_local_full_does_not_determine_split_mode():
    full = dict(continuation=ledger.LOCAL, directional_support=.03, training_rows=[6, 4, 5])
    report = dict(protocol=ledger.PROTOCOL[ledger.LOCAL], fit=full)
    fit = dict(continuation=ledger.POLAR, training_rows=[4, 6])
    splits = {"distal-0": dict(train=[4, 6], test=[5], fit=fit)}
    row, = ledger.partitions("toy", report, splits)
    assert row["split_mode"] == ledger.POLAR and row["support"] == 0
    fit.update(continuation=ledger.LOCAL, directional_support=.06)
    with pytest.raises(ValueError, match="Support increased"):
        list(ledger.partitions("toy", report, splits))
    fit["directional_support"] = 0.
    with pytest.raises(ValueError, match="support and recorded"):
        list(ledger.partitions("toy", report, splits))
    fit["training_rows"] = [6, 4]
    with pytest.raises(ValueError, match="identity"):
        list(ledger.partitions("toy", report, splits))


def test_fit_lookup_rejects_implicit_aliases():
    item = dict(file="fit.csv", reported_file="source.csv")
    tables = {"data/fit.csv": b"same rows", "data/source.csv": b"same rows"}
    sha = sha256(b"same rows").hexdigest()
    result = ledger.table_record(item, tables, sha)
    assert result["input_path"] == "data/fit.csv" and result["same_bytes"] == 1
    solo = dict(slug="tambora", file="fit.csv")
    unique = ledger.table_record(solo, {"data/fit.csv": b"same rows"}, sha)
    assert unique["input_sha256"] == sha and unique["same_bytes"] == unique["reported_path"] == ""
    with pytest.raises(ValueError, match="Missing reported"):
        ledger.table_record(dict(solo, slug="other"), tables, sha)
    tables["data/other.csv"] = b"same rows"
    with pytest.raises(ValueError, match="alias"):
        ledger.table_record(item, tables, sha)
    tables["data/fit.csv"] = b"changed rows"
    with pytest.raises(ValueError, match="Changed fitted"):
        ledger.table_record(item, tables, sha)


def test_offline_rosters_from_member_receipts():
    rosters, members = records("rosters"), records("members")
    assert len(rosters) == len({r["engine_sha256"] for r in rosters}) == 8
    assert {r["roster"] for r in rosters} == {r["roster"] for r in members}
    for row in rosters:
        entries = [m for m in members if row["roster"] == m["roster"]]
        assert len(entries) == len({m["path"] for m in entries})
        for name in ("engine", "python"):
            included = [m for m in entries if m[name] == "1"]
            assert sorted(m["path"] for m in included) == [m["path"] for m in included]
            content = "".join(f'{m["sha256"]}  {m["path"]}\n' for m in included)
            assert sha256(content.encode()).hexdigest() == row[name+"_manifest"]
            assert int(row[name+"_files"]) == len(included)
    inferred = {m["path"]: m["sha256"] for m in members if m["roster"] == sources.INFERRED}
    base = {m["path"]: m["sha256"] for m in members if m["roster"] == sources.EXPANSION}
    assert inferred.keys() < base.keys()
    assert set(base)-set(inferred) == {sources.ASSETS+country+"-sources.json" for country in ("mexico", "iceland")}
    assert [p for p in inferred if inferred[p] != base[p]] == [sources.RELIEF]
    assert inferred[sources.RELIEF] == sources.INFERRED_SHA


def test_offline_report_and_split_totals():
    reports, splits = records("reports"), records("splits")
    assert len(reports) == len({r["slug"] for r in reports}) == 29
    assert len(splits) == len({(s["slug"], s["split"]) for s in splits}) == 245
    assert set(s["slug"] for s in splits) == set(r["slug"] for r in reports)
    matches = {r["roster"]: r for r in records("rosters")}
    counts = Counter(r["matched_roster"] for r in reports)
    assert {k: counts[k] for k in matches} == {k: int(m["matching_reports"]) for k, m in matches.items()}
    for report in reports:
        chosen = matches[report["matched_roster"]]
        assert chosen["engine_sha256"] == report["engine_sha256"]
        group = [s for s in splits if s["slug"] == report["slug"]]
        assert len(group) == int(report["populated_splits"])
        assert sum(s["split_mode"] == "local-direction" for s in group) == int(report["local_splits"])
        for s in group:
            assert s["full_mode"] == report["full_mode"]
            assert sum(int(s[k]) for k in ("training", "held_out", "excluded")) == int(report["observations"])
    assert [r["slug"] for r in reports if r["matches_archive"] == "1"] == ["hudson-1991"]
    assert {r["slug"] for r in reports if r["matched_roster"] == "inferred-105"} == {
        "fuji-1707", "mount-st-helens-1980", "taupo-232", "vesuvius-pollena-472", "kikai-akahoya"}
    assert sum(r["full_mode"] == "local-direction" for r in reports) == 4
    assert sum(s["split_mode"] == "local-direction" for s in splits) == 18
    assert [r["slug"] for r in reports if not r["same_bytes"]] == ["tambora"]
    assert sum(int(r["same_bytes"] or 0) for r in reports) == 6
    assert all((r["input_sha256"] == r["reported_sha256"]) == (r["same_bytes"] == "1") for r in reports)


def test_inferred_digest_among_map_alternatives():
    searches = records("alternatives")
    assert len(searches) == len({s["engine_sha256"] for s in searches}) == 42
    match, = [s for s in searches if s["matches_inferred"] == "1"]
    assert match["engine_files"] == "51" and match["relief_sha256"] == sources.INFERRED_SHA
    assert [match[k] for k in ("iceland", "mexico", "retain_unused_receipts")] == ["0"]*3
    assert [match[k] for k in ("mocho", "hudson", "extra_andes_tiles")] == ["1"]*3
    assert sum(match["engine_sha256"] == r["engine_sha256"] for r in records("reports")) == 5
    assert all(s["extra_andes_tiles"] == "0" or s["mocho"] == "1" for s in searches)


def test_paper_trail_to_the_original_geographic_study():
    with (BASE/"field/outer-pairs.csv").open(newline="", encoding="utf-8") as file:
        outer = {row["eruption"]: row for row in csv.DictReader(file)}
    with (BASE/"field/folds.csv").open(newline="", encoding="utf-8") as file:
        folds = {(r["eruption"], r["design"]+"-"+r["fold"]): r for r in csv.DictReader(file)}
    assert len(outer) == 29 and len(folds) == 245
    for row in records("reports"):
        case = outer[row["slug"]]
        assert row["input_sha256"] == case["input_sha256"]
        assert row["heldout_sha256"] == case["predictions_sha256"]
        assert row["partitions_sha256"] == case["partitions_sha256"]
    for row in records("splits"):
        split = folds[row["slug"], row["split"]]
        assert row["training"] == split["train"] and row["held_out"] == split["test"]


def test_authalic_direction_receipts():
    rows = records("directions")
    expected = {(s["slug"], s["split"]): s["split_mode"] for s in records("splits")}
    expected.update({(s["slug"], "full"): s["full_mode"] for s in records("reports")})
    assert len(expected) == len(rows) == 274
    assert {(s["slug"], s["split"]): s["recorded_mode"] for s in rows} == expected
    nearest = min(rows, key=lambda r: abs(float(r["determinant"])-4))
    assert (nearest["slug"], nearest["split"]) == ("askja-1875", "quadrants-2")
    assert abs(float(nearest["determinant"])-4) > .008
    for r in rows:
        assert r["status"] == "consistent" and r["expected_mode"] == r["recorded_mode"]
        assert (float(r["triangles"]) > 4) == (float(r["determinant"]) > 4) == (r["recorded_mode"] == ledger.LOCAL)
        assert max(float(r["radius_abs_error_km"]), float(r["support_abs_error"])) < 1e-9
        assert not any(int(r[k]) for k in ("arithmetic_flag", "near_threshold", "near_edge", "near_pair"))
