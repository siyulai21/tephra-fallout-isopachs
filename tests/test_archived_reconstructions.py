"""Keep one tracked reconstruction and preserve the earlier source links."""

from pathlib import Path
import subprocess

import pytest

from scripts.wrapped_archive import archive_url, is_archived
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
        assert not subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "--", folder])
