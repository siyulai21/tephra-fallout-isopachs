"""Keep one tracked reconstruction and preserve the earlier source links."""

import csv
from hashlib import sha256
from pathlib import Path
import subprocess

import pytest

from scripts import source_fixtures, wrapped_archive
from scripts.wrapped_archive import archive_url, is_archived
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.publication import MODEL

ROOT = Path(__file__).resolve().parents[1]


def test_live_eruption_tree_contains_one_published_reconstruction():
    if not (ROOT / ".git").exists():
        pytest.skip("The path check uses the repository index")
    paths = set(subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--", "eruptions", "docs/sections"],
    ).decode().split("\0"))
    slugs = {record["slug"] for record in datasets()}
    assert {p for p in paths if p.startswith("docs/sections/")} == {
        f"docs/sections/{slug}.json" for slug in slugs}
    results = {p for p in paths if p.startswith("eruptions/") and "/results/" in p}
    tables = {path for path in results if path.count("/") == 3}
    assert tables == {
        f"eruptions/{slug}/results/principal-volumes.csv" for slug in slugs}

    # Only surveys signed before the section cutover have historical packets.
    with (ROOT / "eruptions/map-reviews.csv").open(encoding="utf-8", newline="") as f:
        reviews = list(csv.DictReader(f))
    reviewed = {r["eruption"] for r in reviews}
    assert len(reviews) == len(reviewed) and reviewed <= slugs
    packets = {Path(path).parts[:4] for path in results - tables}
    assert packets == {("eruptions", slug, "results", MODEL) for slug in reviewed}
    for row in reviews:
        receipt = f"eruptions/{row['eruption']}/results/{MODEL}/artifacts.json"
        assert receipt in paths
        assert sha256((ROOT / receipt).read_bytes()).hexdigest() == row["artifacts_sha256"]


def test_archived_paths_do_not_include_current_products():
    archived = "eruptions/campanian-ignimbrite/results/wrapped-black-sea-201/deposit.png"
    assert is_archived(archived)
    assert archive_url(archived, raw=True).startswith("https://raw.githubusercontent.com/")
    assert archive_url(archived).endswith(archived)
    with pytest.raises(ValueError, match="wrapped archive"):
        archive_url(f"eruptions/mazama/results/{MODEL}/deposit.png")


def test_historical_comparisons_replay_outside_the_index():
    folder = "comparisons/wrapped-angular-covariance"
    assert (ROOT / folder / "idw-control/PROTOCOL.md").is_file()
    if (ROOT / ".git").exists():
        assert not subprocess.check_output([
            "git", "-C", str(ROOT), "ls-files", "--", folder, *source_fixtures.REPLAY_PATHS,
        ])


def test_replay_refuses_to_use_local_edits_or_redirects(tmp_path, monkeypatch):
    from contextlib import nullcontext

    path = "benchmarks/wrapped_angular/verify.py"
    local = tmp_path / path
    local.parent.mkdir(parents=True)
    local.write_text("local work")
    monkeypatch.setattr(source_fixtures, "_source", lambda *args: nullcontext((ROOT, False)))
    monkeypatch.setattr(source_fixtures, "_entries", lambda *args: {path: "0" * 40})
    args = ROOT, tmp_path, True, wrapped_archive.REPLAY_EDITION, None
    with pytest.raises(ValueError, match="Local replay file differs"):
        source_fixtures._restore_tree(*args)
    assert local.read_text() == "local work"
    local.rename(tmp_path / "original")
    local.symlink_to(tmp_path / "original")
    with pytest.raises(ValueError, match="Archive path"):
        source_fixtures._restore_tree(*args)


def test_review_plate_edition_and_local_pixels_match():
    for name, checksum in wrapped_archive.PLATES.items():
        path = ROOT / name
        assert name.startswith("data/audits/") and path.suffix == ".png"
        assert sha256(path.read_bytes()).hexdigest() == checksum
        link = wrapped_archive.plate_link(path.parent, path.name)
        assert link.startswith("https://raw.githubusercontent.com/")
        assert f"/{wrapped_archive.REPLAY_EDITION}/" in link
