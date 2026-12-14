"""A session can obtain a coherent, independently checked, small snapshot."""

import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest

from scripts import research_packet as packet


@pytest.fixture
def repo(tmp_path, monkeypatch):
    if shutil.which("git") is None or subprocess.run(["git", "--no-lazy-fetch", "--version"]).returncode:
        pytest.skip("The export builder needs Git with --no-lazy-fetch")
    # No inherited index, hooks, or project files from another worktree.
    for key in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "no-global"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    base = tmp_path / "checkout"
    base.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
            cwd=base,
            text=True,
        ).strip()

    git("init", "-q", "--object-format=sha1", "--template=")
    for name in packet.selection((packet.ROOT / packet.LIST).read_bytes()):
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(packet.ROOT / name, base / name)
    (base / "docs/research/never-added-to-list.md").write_text("not in selection")

    def record():
        git("add", ".")
        return git("commit-tree", git("write-tree"), "-m", "test edition")

    return base, record


def test_literal_snapshot_is_reproducible_and_checkable_without_git(repo, tmp_path):
    root, record = repo
    rev = record()
    (root / "AGENTS.md").write_text("uncommitted draft")
    (root / "private.txt").write_text("untracked")
    (root / packet.LIST).write_text("private.txt")
    expected = packet.build(root, rev)
    assert packet.build(root, rev) == expected
    with zipfile.ZipFile(io.BytesIO(expected)) as z:
        assert z.read("REVISION").decode().strip() == rev
        manifest = json.loads(z.read("MANIFEST.json"))
        assert manifest["commit"] == rev
        paths = packet.selection(z.read(packet.LIST))
        assert set(paths) == {e["path"] for e in manifest["files"]}
        assert set(paths) | {"START-HERE.txt", "REVISION", "MANIFEST.json"} == set(z.namelist())
        assert "docs/research/never-added-to-list.md" not in paths
        assert "private.txt" not in paths
        for entry in manifest["files"]:
            data = z.read(entry["path"])
            assert data == (packet.ROOT / entry["path"]).read_bytes()
            assert packet.digest(data) == entry["sha256"] and len(data) == entry["bytes"]
        check = tmp_path / "check.py"
        check.write_bytes(z.read("scripts/research_packet.py"))
    path = tmp_path / "handover.zip"
    packet.publish(path, expected)
    with pytest.raises(FileExistsError):
        packet.publish(path, b"different")
    # An independently trusted verifier needs no extraction or source tree.
    token = packet.digest(expected)
    run = subprocess.check_output(
        [sys.executable, "-IS", str(check), "--verify", str(path), "--sha256", token], cwd=tmp_path, text=True
    )
    assert token in run
    path.write_bytes(expected + b"trailing bytes")
    with pytest.raises(ValueError, match="SHA-256"):
        packet.verify(path, token)


def test_require_regular_committed_content(repo):
    root, record = repo
    with pytest.raises(ValueError, match="full lowercase"):
        packet.build(root, "HEAD")
    source = root / "AGENTS.md"
    source.rename(root / "before")
    with pytest.raises(ValueError, match="Files missing"):
        packet.build(root, record())
    source.write_bytes(b"\x00")
    with pytest.raises(ValueError, match="complete text"):
        packet.build(root, record())
    source.write_bytes(b"x" * (packet.MAX_MEMBER + 1))
    with pytest.raises(ValueError, match="Oversize"):
        packet.build(root, record())
    source.rename(root / "big")
    try:
        source.symlink_to("before")
    except OSError:
        pytest.skip("This platform cannot create a test symlink")
    with pytest.raises(ValueError, match="regular file"):
        packet.build(root, record())


@pytest.mark.parametrize(
    "unsafe",
    [
        "/a",
        "../a.md",
        "docs/research/../a.md",
        "docs/research//a.md",
        "docs/research/.git/work.md",
        "docs/research/AGENTS.MD",
        "docs/research/work/a.xlsx",
        "docs/research/*.md",
        "-p",
        "results/hidden.csv",
        "data/sources/archive.zip",
        "data/inputs/other.csv",
        "eruptions/tambora/results/wrapped-angular-covariance/forecasts.json",
        "AGENTS.md",
    ],
)
def test_disallow_expansion_and_surprise_content(unsafe):
    data = (packet.ROOT / packet.LIST).read_bytes()
    with pytest.raises(ValueError):
        packet.selection(data + unsafe.encode() + b"\n")
