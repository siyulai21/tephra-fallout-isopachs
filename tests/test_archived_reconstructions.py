"""Keep one tracked reconstruction and preserve the earlier source links."""

from pathlib import Path
import subprocess

import pytest

from benchmarks import source_fixtures as wrapped_archive
from benchmarks.source_fixtures import archive_url, is_archived
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.publication import MODEL

ROOT = Path(__file__).resolve().parents[1]


def test_live_eruption_tree_contains_one_published_reconstruction():
    if not (ROOT / ".git").exists():
        pytest.skip("The path check uses the repository index")
    paths = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--", "eruptions"],
    ).decode().split("\0")
    live = {}
    for path in paths:
        parts = Path(path).parts
        if len(parts) >= 5 and parts[2] == "results":
            live.setdefault(parts[1], set()).add(parts[3])
    assert live == {record["slug"]: {MODEL} for record in datasets()}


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
            "git", "-C", str(ROOT), "ls-files", "--", folder, *wrapped_archive.REPLAY_PATHS,
        ])


def test_replay_refuses_to_use_local_edits_or_redirects(tmp_path, monkeypatch):
    from contextlib import nullcontext

    path = "benchmarks/wrapped_angular/verify.py"
    local = tmp_path / path
    local.parent.mkdir(parents=True)
    local.write_text("local work")
    monkeypatch.setattr(wrapped_archive, "_source", lambda *args: nullcontext((ROOT, False)))
    monkeypatch.setattr(wrapped_archive, "_entries", lambda *args: {path: "0" * 40})
    args = ROOT, tmp_path, True, wrapped_archive.REPLAY_EDITION, None
    with pytest.raises(ValueError, match="Local replay file differs"):
        wrapped_archive._restore_tree(*args)
    assert local.read_text() == "local work"
    local.rename(tmp_path / "original")
    local.symlink_to(tmp_path / "original")
    with pytest.raises(ValueError, match="Archive path"):
        wrapped_archive._restore_tree(*args)


def test_review_plate_edition_and_local_pixels_match():
    from hashlib import sha256

    for name, checksum in wrapped_archive.PLATES.items():
        path = ROOT / name
        assert name.startswith("data/audits/") and path.suffix == ".png"
        assert sha256(path.read_bytes()).hexdigest() == checksum
        link = wrapped_archive.plate_link(path.parent, path.name)
        assert link.startswith("https://raw.githubusercontent.com/")
        assert f"/{wrapped_archive.REPLAY_EDITION}/" in link
