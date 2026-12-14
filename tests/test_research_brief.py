"""A handover should be usable from an export, without access to any private calculation."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts.research_brief import ROOT, agenda, changes, history_note


def make_example(root):
    directory = root / "docs/research"
    (directory / "work").mkdir(parents=True)
    (directory / "README.md").write_text("[Case](work/case.md)\n")
    (root / "ledger").mkdir()
    (root / "ledger/table.csv").write_text("location,depth\n")
    path = directory / "work/case.md"
    path.write_text(
        f"# Could a repeated site explain the peak?\n\nReviewed 2026-12-14 UTC at `{'b' * 40}`.\n\n"
        "## Evidence\n\n[Ledger](../../../ledger/) and [source](https://example.org/).\n\n"
        "## Next test\n\nCheck the original site log.\n\n"
        "## Decision\n\nMerge if the sample IDs match.\n\n## Recovery\n\nRead the table.\n"
    )
    return path


def test_all_research_handovers_readable():
    topics = agenda()
    assert topics and all(t.text and t.action and t.evidence for t in topics)
    assert all(not p.startswith("results/") for t in topics for p in t.evidence)
    assert ROOT == Path(__file__).resolve().parents[1]


def test_export_and_changed_evidence(tmp_path):
    make_example(tmp_path)
    (topic,) = agenda(tmp_path)
    assert topic.action == "Check the original site log."
    assert topic.external == 1 and topic.evidence == ("ledger",)
    assert changes(tmp_path, topic.revision) is None
    assert "unavailable" in history_note(topic, None)
    assert "Recheck" in history_note(topic, ("ledger/table.csv",))
    assert "Recheck" in history_note(topic, ("ledger",))
    assert "Recheck" not in history_note(topic, ("ledger-old/table.csv",))


def test_from_unrelated_cwd_without_site_packages_or_history(tmp_path):
    root = tmp_path / "export"
    make_example(root)
    (root / "scripts").mkdir()
    script = shutil.copy(ROOT / "scripts/research_brief.py", root / "scripts")
    run = subprocess.run(
        [sys.executable, "-IS", script, "--topic", "case", "--changes"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Check the original site log." in run.stdout
    assert "History comparison unavailable" in run.stdout
    assert "External links unverified: 1" in run.stdout


@pytest.mark.parametrize(
    "key, replacement",
    [
        ("2026-12-14", "2026-02-29"),
        ("b" * 40, "main"),
        ("Merge if the sample IDs match.", ""),
        ("## Decision", "## Recovery"),
        ("../../../ledger/", "../../../missing"),
        ("../../../ledger/", "../../../../"),
        ("../../../ledger/", "https://example.org/"),
    ],
)
def test_reject_incomplete_or_ambiguous_handover(tmp_path, key, replacement):
    path = make_example(tmp_path)
    path.write_text(path.read_text().replace(key, replacement))
    with pytest.raises(ValueError):
        agenda(tmp_path)


@pytest.mark.parametrize("line", ["[Case](work/case.md)", "[Other](work/other.md)"])
def test_no_duplicate_or_absent_topics(tmp_path, line):
    make_example(tmp_path)
    index = tmp_path / "docs/research/README.md"
    index.write_text(index.read_text() + line)
    with pytest.raises(ValueError):
        agenda(tmp_path)


def test_unlisted_handover(tmp_path):
    path = make_example(tmp_path)
    path.with_name("orphan.md").write_text(path.read_text())
    with pytest.raises(ValueError, match="orphan"):
        agenda(tmp_path)
