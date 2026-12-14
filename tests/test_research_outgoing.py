"""Check that an innocuous final tree cannot hide an earlier source version."""

from hashlib import sha256
import json
import shutil
import subprocess
import sys

import pytest

from scripts import research_outgoing as audit


@pytest.fixture
def project(tmp_path, monkeypatch):
    if not shutil.which("git") or subprocess.run(["git", "--no-lazy-fetch", "--version"]).returncode:
        pytest.skip("The full inventory needs Git with lazy fetching disabled")
    for key in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_GRAFT_FILE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "no-config"))
    root = tmp_path / "independent review"
    root.mkdir()

    def git(*args, data=None):
        return (
            subprocess.check_output(
                ["git", "-c", "user.name=Reviewer", "-c", "user.email=review@example.invalid", *args],
                input=data,
                cwd=root,
            )
            .decode()
            .strip()
        )

    git("init", "-q", "--template=", "--object-format=sha1")

    def commit(changes, *parents):
        git("read-tree", parents[0] if parents else "--empty")
        for path, spec in changes.items():
            if spec is None:
                git("update-index", "--force-remove", "--", path)
                continue
            mode, content = spec if isinstance(spec, tuple) else ("100644", spec)
            oid = content if mode == "160000" else git("hash-object", "-w", "--stdin", data=content)
            git("update-index", "--add", "--cacheinfo", mode, oid, path)
        return git(
            "commit-tree",
            git("write-tree"),
            *[x for parent in parents for x in ("-p", parent)],
            "-m",
            "synthetic history",
        )

    base = commit({"old.md": b"existing\n"})
    return root, git, commit, base


def test_deleted_and_replaced_material(project):
    root, git, commit, base = project
    fake = b"%PDF-test only, not a document"
    transient = commit({"removed.csv": b"PK\x03\x04\x00", "report.md": fake}, base)
    final = commit({"removed.csv": None, "report.md": b"new"}, transient)
    a = audit.inventory(root, base, final)
    assert [r["commit"] for r in a["commits"]] == [transient, final]
    assert a["flagged_versions"] == 2 and a["new_blobs"] == 3
    assert sha256(fake).hexdigest() in [x["sha256"] for x in a["blobs"].values()]
    assert {r["action"] for r in a["commits"][-1]["changes"]} == {"D", "M"}
    assert "test only" not in json.dumps(a)


def test_discarded_merge_history_and_manual_resolution(project):
    root, git, commit, base = project
    fork = commit({"side.xlsx": b"synthetic marker"}, base)
    work = commit({"notes.md": b"review"}, base)
    joined = commit({"answer.md": b"new at merge"}, work, fork)
    assert "side.xlsx" not in git("ls-tree", "--name-only", joined)
    data = audit.inventory(root, base, joined)
    assert {c["commit"] for c in data["commits"]} == {work, fork, joined}
    assert data["flagged_versions"] == 1
    assert {p["path"] for c in data["commits"] for p in c["changes"]} == {
        "notes.md",
        "side.xlsx",
        "answer.md",
    }
    assert data["commits"][-1]["parents"] == [work, fork]


def test_reused_blobs_under_different_names_and_modes(project):
    root, git, commit, base = project
    content = b"existing\n"
    other = commit(
        {
            "same.md": content,
            "other.pdf": content,
            "newline\nin.md": content,
            "link.txt": ("120000", b"existing\n"),
            "external": ("160000", base),
        },
        base,
    )
    a = audit.inventory(root, base, other)
    assert a["new_blobs"] == 0 and len(a["blobs"]) == 1
    assert a["flagged_versions"] == 4
    rows = {r["path"]: r["flags"] for r in a["commits"][0]["changes"]}
    assert "symlink" in rows["link.txt"]
    assert "submodule" in rows["external"]
    assert "review-name" in rows["newline\nin.md"]
    assert "review-format" in rows["other.pdf"] and not rows["same.md"]


def test_foreign_root_parent_and_real_parent_graph(project):
    root, git, commit, base = project
    foreign = commit({"hidden.json": b"xyz\xff"})
    final = commit({}, base, foreign)
    substitute = commit({"hidden.json": b"clean"})
    git("replace", foreign, substitute)
    data = audit.inventory(root, base, final)
    assert data["flagged_versions"] == 1 and data["commits"][0]["parents"] == []
    assert data["commits"][0]["changes"][0]["flags"] == ["non-utf8"]
    assert not audit.inventory(root, final, final)["commits"]
    for short in (final[:8], "--all", "HEAD", "0" * 64):
        with pytest.raises(ValueError, match="full lowercase"):
            audit.inventory(root, base, short)
    with pytest.raises(ValueError, match="ancestor"):
        audit.inventory(root, foreign, base)
    (root / ".git" / "shallow").write_text(base + "\n")
    with pytest.raises(ValueError, match="Shallow"):
        audit.inventory(root, base, final)


def test_utf8_boundaries_lfs_and_threshold(project):
    root, git, commit, base = project
    valid = b"X" * 65535 + "φ".encode()
    last = commit(
        {
            "complete.csv": valid,
            "broken.csv": valid[:-1],
            "large.csv": b"x" * (audit.BULK + 1),
            "reference.md": b"version https://git-lfs.github.com/spec/v1\n",
        },
        base,
    )
    report = audit.inventory(root, base, last)
    details = {r["path"]: r["flags"] for r in report["commits"][0]["changes"]}
    assert not details["complete.csv"]
    assert details["broken.csv"] == ["non-utf8"]
    assert details["large.csv"] == ["large"]
    assert details["reference.md"] == ["lfs-pointer"]


def test_raw_text_outside_the_final_tree_and_reused_path(project):
    root, git, commit, base = project
    fork = commit({"data/sources/logs/a.csv": b"existing\n", "RAW/a.md": b"receipt"}, base)
    work = commit({"summary.csv": b"existing\n"}, base)
    final = commit({}, work, fork)
    report = audit.inventory(root, base, final)
    assert report["new_blobs"] == 1 and report["flagged_versions"] == 2
    flags = {row["path"]: row["flags"] for c in report["commits"] for row in c["changes"]}
    assert flags == {
        "data/sources/logs/a.csv": ["source-location"],
        "RAW/a.md": ["source-location"],
        "summary.csv": [],
    }


def test_structured_and_embedded_sources_in_small_text(project):
    root, git, commit, base = project
    geo = b'{"type": "FeatureCollection", "features": []}'
    asc = b'{"geoMetry"' + b"\r\n " * 40000 + b":null}"
    encoded = b"x" * 65533 + b"data:image/jpeg;base64,ZmFrZQ=="
    incoming = commit(
        {
            "notes.txt": geo,
            "data/sources/tiny/layer.json": geo,
            "split.csv": asc,
            "report.md": encoded,
            "analysis.json": b'{"layers_checked": 2, "geometry_count": 2}',
        },
        base,
    )
    final = commit({"notes.txt": b"replaced"}, incoming)
    report = audit.inventory(root, base, final)
    rows = {row["path"]: row["flags"] for row in report["commits"][0]["changes"]}
    assert rows["notes.txt"] == rows["split.csv"] == ["spatial-records"]
    assert rows["data/sources/tiny/layer.json"] == ["source-location", "spatial-records"]
    assert rows["report.md"] == ["embedded-object"] and not rows["analysis.json"]
    assert report["flagged_versions"] == 4
    assert report["commits"][1]["changes"][0]["flags"] == []


def test_source_location_fails_expect_text_even_with_plain_notes(project):
    root, git, commit, base = project
    script = root / "scripts/research_outgoing.py"
    script.parent.mkdir()
    shutil.copyfile(audit.__file__, script)
    final = commit({"data/sources/paper/README.md": b"citation only"}, base)
    cmd = [sys.executable, "-IS", str(script), "--base", base, "--head", final, "--expect-text"]
    result = subprocess.run(cmd, capture_output=True, cwd=root.parent)
    assert result.returncode == 1 and b"source-location" in result.stdout
    assert b"citation only" not in result.stdout + result.stderr


def test_cli_opt_in_gate_and_absence_of_source_contents(project):
    root, git, commit, base = project
    body = b"PRIVATE-TEST-MARKER"
    script = root / "scripts/research_outgoing.py"
    script.parent.mkdir()
    shutil.copyfile(audit.__file__, script)
    final = commit({"binary.docx": body}, base)
    git("config", "remote.origin.url", "https://example.invalid")
    cmd = [sys.executable, "-IS", str(script), "--base", base, "--head", final]
    for flags, code in [([], 0), (["--expect-text", "--json"], 1)]:
        r = subprocess.run([*cmd, *flags], capture_output=True, cwd=root.parent)
        assert r.returncode == code and body not in r.stdout + r.stderr
        assert b"flagged path versions" in r.stderr
        if "--json" in flags:
            assert json.loads(r.stdout) == audit.inventory(root, base, final)
        else:
            assert b"binary.docx" in r.stdout and sha256(body).hexdigest().encode() in r.stdout
    assert not git("remote", "get-url", "origin").startswith("file:")
