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


def test_agenda_alone_replays_without_case_files_or_private_notes(repo, tmp_path):
    root, record = repo
    # A tree with only guidance is sufficient even when the example
    # manifest refers to study objects that this session cannot read.
    for path in packet.selection((root / packet.LIST).read_bytes()):
        if path.startswith(("data/", "eruptions/", "benchmarks/", "comparisons/")):
            (root / path).rename(tmp_path / path.replace("/", "--"))
    (root / "results/research").mkdir(parents=True)
    (root / "results/research/README.md").write_text("private sentinel")
    revision = record()
    with pytest.raises(ValueError, match="Files missing"):
        packet.build(root, revision)
    data = packet.build(root, revision, agenda_only=True)
    assert data == packet.build(root, revision, agenda_only=True) and b"private sentinel" not in data
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert b"Agenda only" in z.read("START-HERE.txt")
        assert "docs/research/field-candidates.json" not in z.namelist()
        assert not any(
            p.startswith(("results/", "data/", "eruptions/", "benchmarks/", "comparisons/"))
            for p in z.namelist()
        )
        assert "docs/research/never-added-to-list.md" not in z.namelist()
        manifest = json.loads(z.read("MANIFEST.json"))
        assert manifest["scope"] == "agenda" and manifest["commit"] == revision
        assert set(z.namelist()) == {r["path"] for r in manifest["files"]} | {
            "MANIFEST.json",
            "START-HERE.txt",
            "REVISION",
        }
        folder = tmp_path / "isolated"
        z.extractall(folder)
    r = subprocess.run(
        [sys.executable, "-IS", "scripts/research_brief.py", "--partial", "--plans"],
        cwd=folder,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Partial checkout" in r.stdout and "design absent here" in r.stdout
    assert not (folder / ".git").exists() and not (folder / "results").exists()


def test_agenda_and_manifest_disagreement_fails_closed(repo):
    root, record = repo
    page = root / packet.AGENDA
    page.write_text(page.read_text() + "[Unexpected](work/unfiled.md)\n")
    with pytest.raises(ValueError, match="Reconcile"):
        packet.build(root, record(), agenda_only=True)
    page.write_text(page.read_text() + "[Duplicate](work/unfiled.md)\n")
    with pytest.raises(ValueError, match="agenda link"):
        packet.build(root, record(), agenda_only=True)


@pytest.mark.parametrize(
    "unsafe",
    [
        "/a",
        "../a.md",
        "docs/research/../a.md",
        "docs/research//a.md",
        "docs/research/.git/work.md",
        "docs/methods/unlisted.md",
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
    # A full release list can make every bad path fail the length test first.
    data = "\n".join(sorted(packet.REQUIRED)) + "\n"
    message = "Duplicate selection" if unsafe == "AGENTS.md" else "Unexpected handover path"
    with pytest.raises(ValueError, match=message):
        packet.selection((data + unsafe + "\n").encode())


def test_selection_path_budget_is_independent_of_the_field_list():
    names = sorted(packet.REQUIRED)
    names.extend(f"docs/research/note-{i}.md" for i in range(packet.MAX_PATHS - len(names)))
    body = ("\n".join(names) + "\n").encode()
    assert packet.selection(body) == names
    with pytest.raises(ValueError, match="selection length"):
        packet.selection(body + b"docs/research/extra.md\n")
    assert packet.MAX_MEMBER == 512 * 1024 and packet.MAX_PACKET == 2 * 1024**2


def test_methods_only_checks_invented_inputs(repo, tmp_path):
    root, record = repo
    revision = record()
    with pytest.raises(ValueError, match="scope"):
        packet.build(root, revision, methods=True, agenda_only=True)
    archive = packet.build(root, revision, methods=True)
    assert archive == packet.build(root, revision, methods=True)
    with zipfile.ZipFile(io.BytesIO(packet.build(root, revision, agenda_only=True))) as z:
        guidance = set(z.namelist())
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        manifest = json.loads(z.read("MANIFEST.json"))
        assert manifest["scope"] == "methods" and manifest["commit"] == revision
        assert set(z.namelist()) - guidance == packet.METHODS
        assert not any(p.startswith(("data/", "eruptions/", "results/")) for p in z.namelist())
        extras = {"START-HERE.txt", "REVISION", "MANIFEST.json"}
        assert set(z.namelist()) == {x["path"] for x in manifest["files"]} | extras
        assert not any(p.endswith((".zip", ".npz", ".png")) for p in z.namelist())
        work = tmp_path / "methods"
        z.extractall(work)
    for script, key in [
        ("contour_error", "6.821336996"),
        ("contour_check", "All independent mixture checks passed"),
        ("paired_isopachs", "(1/6, 1/2)"),
        ("paired_check", "Independent corner checks passed"),
        ("paired_visits", "Joint example h = 0.47568"),
        ("paired_certificate", "0.460068 < Pr(both visits) < 0.460069"),
        ("visit_order", "Either order or an exact tie"),
        ("nested_isopachs", "intersection 3/5408 IoU 3/2701"),
        ("polar_area", "Absolute within 1 square unit. Relative exceeds 5%."),
        ("report_moments", "7/64"),
        ("report_selection", "match through 7 sites"),
        ("report_refitting", "paired -2 18 2 False"),
        ("report_extension", "51 -24427606897/1273526100000000 124527707/3405150000000 True True"),
        ("target_robustness", "Fewest unrestricted edits for both masks 2"),
        ("target_tradeoffs", "Exact comparisons verified on the grid 948"),
        ("wrapped_angular/instrument_audit", "0.870226"),
        ("wrapped_angular/volume_detection", "shifts · 54 rows"),
        ("wrapped_angular/volume_effort", "surveys · 270 rows"),
        ("wrapped_angular/lattice_loss", "+0.011972 +0.011646 0.795813 0.804579 -0.008766"),
    ]:
        name = "benchmarks/" + script + ".py"
        flags = {"paired_check": ["--quick"], "visit_order": ["2/3", "7/18", "1/2"]}.get(script, [])
        command = " ".join(["python", "-IS", name, *flags])
        assert command in {line.strip() for line in (work / "START-HERE.txt").read_text().splitlines()}
        report = subprocess.check_output(
            [sys.executable, "-IS", str(work / name), *flags], cwd=tmp_path, text=True
        )
        assert key in report
        if script == "report_refitting":
            assert "regional slopes at loss 11 or higher for costs 2, 3, 4 -4 0 4" in report
    # Removing a required example from the list fails without blocking a plain agenda.
    names = (root / packet.LIST).read_text()
    (root / packet.LIST).write_text(names.replace("benchmarks/report_moments.py\n", ""))
    revision = record()
    with pytest.raises(ValueError, match="Reconcile"):
        packet.build(root, revision, methods=True)
    packet.build(root, revision, agenda_only=True)


@pytest.mark.parametrize("scope", [{}, {"agenda_only": True}, {"methods": True}])
def test_recheck_a_returned_copy_against_known_archive(repo, tmp_path, scope):
    root, record = repo
    rev = record()
    body = packet.build(root, rev, **scope)
    original = tmp_path / "in.zip"
    packet.publish(original, body)
    copy = tmp_path / "copy"
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        z.extractall(copy)
        count = len(z.namelist())
    (copy / "unrelated.txt").write_text("Private draft")
    tool = packet.ROOT / "scripts/research_packet.py"
    cmd = [
        sys.executable,
        "-IS",
        str(tool),
        "--verify",
        str(original),
        "--sha256",
        packet.digest(body),
        "--directory",
        str(copy),
    ]
    result = subprocess.check_output(cmd, cwd=tmp_path, text=True)
    assert f"{count} selected files and receipts match" in result
    assert "Extra files" in result
    guide = (copy / "START-HERE.txt").read_text()
    assert "research_brief.py --available" in guide
    assert "research_designs.py --topic NAME --verify FOLDER" in guide
    assert (copy / "scripts/research_designs.py").is_file()
    assert not (copy / "scripts/research_history.py").exists()
    scanner = subprocess.run(
        [sys.executable, "-IS", "scripts/research_designs.py", "--verify", str(tmp_path / "absent")],
        cwd=copy,
        text=True,
        capture_output=True,
    )
    assert scanner.returncode == 2 and "regular folder" in scanner.stderr
    choices = subprocess.check_output(
        [sys.executable, "-IS", "scripts/research_brief.py", "--available"], cwd=copy, text=True
    )
    assert "three-site calculation" in choices
    assert ("Historical /" in choices) == (not scope)
    assert ("Synthetic /" in choices) == (not scope.get("agenda_only"))
    assert ("field roster" in choices) == (not scope)
    # Strict reads keep failing on incomplete data even after identifying examples.
    strict = subprocess.run(
        [sys.executable, "-IS", "scripts/research_brief.py"], cwd=copy, capture_output=True, text=True
    )
    assert strict.returncode and "--partial or --available" in strict.stderr
    (copy / "docs/research/SESSION.md").rename(copy / "saved.md")
    with pytest.raises(ValueError, match="SESSION"):
        packet.check_directory(copy, body)
    missing = subprocess.run(cmd, cwd=tmp_path, text=True, capture_output=True)
    assert missing.returncode == 2 and "Missing or changed copy of docs/research/SESSION.md" in missing.stderr
    assert "Traceback" not in missing.stderr and not missing.stdout
    (copy / "saved.md").rename(copy / "docs/research/SESSION.md")
    (copy / "REVISION").write_text("0" * 40 + "\n")
    with pytest.raises(ValueError, match="REVISION"):
        packet.check_directory(copy, body)
    # Hash verification precedes opening the directory even when both are wrong.
    cmd[cmd.index(packet.digest(body))] = "f" * 64
    r = subprocess.run(cmd, cwd=tmp_path, text=True, capture_output=True)
    assert r.returncode == 2 and "SHA-256 mismatch" in r.stderr and "changed copy" not in r.stderr
    assert not r.stdout and "Traceback" not in r.stderr


def test_incomplete_archive_and_failed_creation_are_errors(tmp_path):
    tool = packet.ROOT / "scripts/research_packet.py"
    path = tmp_path / "incomplete.zip"
    path.write_bytes(b"an incomplete handover")

    def reject(*args):
        call = subprocess.run(
            [sys.executable, "-IS", str(tool), *args], cwd=tmp_path, text=True, capture_output=True
        )
        assert call.returncode == 2 and "error:" in call.stderr
        assert "Traceback" not in call.stderr and not call.stdout
        return call.stderr

    # A matching hash does not make a malformed packet usable as an extraction.
    error = reject("--verify", path, "--sha256", packet.digest(path.read_bytes()), "--directory", tmp_path)
    assert "zip" in error.lower()
    reject("--verify", tmp_path / "missing", "--sha256", "0" * 64)
    reject("--build", path, "--revision", "not-a-revision")
    assert path.read_bytes() == b"an incomplete handover"


def test_no_indirection_when_rechecking_packet(repo, tmp_path):
    root, record = repo
    body = packet.build(root, record(), agenda_only=True)
    target = tmp_path / "extracted"
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        z.extractall(target)
    path = target / "docs"
    path.rename(target / "extra-docs")
    try:
        path.symlink_to("extra-docs", target_is_directory=True)
    except OSError:
        pytest.skip("Needs symlinks")
    with pytest.raises(ValueError, match="Symbolic link"):
        packet.check_directory(target, body)
    assert not (target / "other").exists()


def test_separate_review_entry_precedes_director_activity(repo, tmp_path):
    root, record = repo
    revision = record()
    for name, options in [
        ("agenda", dict(agenda_only=True)),
        ("methods", dict(methods=True)),
        ("expanded", {}),
    ]:
        body = packet.build(root, revision, **options)
        changed = io.BytesIO()
        dst = tmp_path / name
        with zipfile.ZipFile(io.BytesIO(body)) as full, zipfile.ZipFile(changed, "w") as short:
            text = full.read("START-HERE.txt").decode("ascii")
            assert text.index(packet.REVIEW) < text.index("Read AGENTS.md") < text.index("Open first readings")
            assert text.index("--check-register") < text.index("--verify")
            if "python -IS" in text:
                assert text.index("Open first readings") < text.index("python -IS")
            session = full.read("docs/research/SESSION.md")
            assert session.index(b"Open first readings") < session.index(b"research_brief.py")
            assert b"SESSION.md#open-first-readings" in full.read("AGENTS.md")
            assert b"results/research/READINGS.md" in session
            assert "results/research/READINGS.md" not in full.namelist()
            assert full.read(packet.CHECKPOINTS) == (root / packet.CHECKPOINTS).read_bytes()
            assert full.read(packet.CHARTER) == (root / packet.CHARTER).read_bytes()
            assert full.read(packet.RESEARCH_PLAN) == (root / packet.RESEARCH_PLAN).read_bytes()
            review = full.read(packet.REVIEW)
            assert review == (root / packet.REVIEW).read_bytes()
            assert b"before comparison" in review and b"research_brief.py" not in review
            full.extractall(dst)
            for entry in full.infolist():
                if entry.filename != packet.REVIEW:
                    short.writestr(entry, full.read(entry))
        with pytest.raises(ValueError, match="listed review instructions"):
            packet.check_directory(dst, changed.getvalue())
        (dst / packet.REVIEW).write_text("unreviewed replacement")
        with pytest.raises(ValueError, match="REVIEW"):
            packet.check_directory(dst, body)


def test_explicit_local_check_survives_offline_and_excludes_private_material(repo):
    root, record = repo
    separate = root / "results/research"
    separate.mkdir(parents=True)
    (separate / "README.md").write_text("unpublished handover sentinel")
    current = record()
    prior = root / packet.LIST
    newer = {packet.HANDOVER, packet.CHARTER, packet.RESEARCH_PLAN}
    prior.write_text("".join(line for line in prior.read_text().splitlines(keepends=True)
                             if line.strip() not in newer))
    old = record()
    for options in (dict(agenda_only=True), dict(methods=True), {}):
        for revision in (current, old):
            data = packet.build(root, revision, **options)
            assert b"unpublished handover sentinel" not in data
            assert packet.packet_index(data)[0] == revision
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for path in newer:
                    assert (path in z.namelist()) is (revision == current)
                assert (b"authorized local handover" in z.read("START-HERE.txt")) is (revision == current)
                if revision == current:
                    assert z.read(packet.HANDOVER) == (root / packet.HANDOVER).read_bytes()


def test_distinguish_a_missing_survey_from_an_earlier_edition(repo):
    root, record = repo
    source = root / packet.LIST
    # Even losing every entry specific to the effort study should be visible.
    names = source.read_text().splitlines(keepends=True)
    prior = [
        n for n in names if "/diffuse/reporting/effort/" not in n and not n.endswith("/volume_effort.py\n")
    ]
    assert len(names) - len(prior) == 7
    source.write_text("".join(prior))
    revision = record()
    with pytest.raises(ValueError, match="Reconcile"):
        packet.build(root, revision, methods=True)
    with pytest.raises(ValueError, match="Incomplete portable survey"):
        packet.build(root, revision)
    packet.build(root, revision, agenda_only=True)
    # Simulate an edition whose reader did not yet offer the new study.
    reader = root / packet.BRIEF
    source.write_text("".join(n for n in prior if n.strip() not in packet.PAIRS))
    reader.write_text(
        reader.read_text()
        .replace("volume_effort.py", "older_example.py")
        .replace("paired_visits.py", "older_example.py")
    )
    old = record()
    for methods in (True, False):
        body = packet.build(root, old, methods=methods)
        assert packet.packet_index(body)[0] == old
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            assert ("benchmarks/wrapped_angular/volume_detection.py" in z.namelist()) == (not methods)
            assert b"volume_effort.py" not in z.read("START-HERE.txt")


def test_distinguish_a_missing_paired_search_from_an_earlier_edition(repo):
    root, record = repo
    source = root / packet.LIST
    names = set(source.read_text().splitlines())
    assert packet.PAIRS <= names
    for omitted in (packet.PAIRS, {"benchmarks/paired_certificate.py"}):
        source.write_text("".join(p + "\n" for p in sorted(names - omitted)))
        revision = record()
        with pytest.raises(ValueError, match="Reconcile"):
            packet.build(root, revision, methods=True)
        with pytest.raises(ValueError, match="Incomplete portable paired visits"):
            packet.build(root, revision)
        packet.build(root, revision, agenda_only=True)
    reader = root / packet.BRIEF
    reader.write_text(reader.read_text().replace("paired_visits.py", "older_example.py"))
    # A partial selection remains invalid even without the guide entry.
    with pytest.raises(ValueError, match="Incomplete portable paired visits"):
        packet.build(root, record())
    source.write_text("".join(p + "\n" for p in sorted(names - packet.PAIRS)))
    old = record()
    for methods in (True, False):
        body = packet.build(root, old, methods=methods)
        assert packet.packet_index(body)[0] == old
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            assert packet.SURVEY <= set(z.namelist())
            assert not packet.PAIRS.intersection(z.namelist())
            assert b"paired_visits.py" not in z.read("START-HERE.txt")


@pytest.mark.parametrize(
    "omitted",
    [
        {"benchmarks/paired_visits.py"},
        set(packet.PAIRS),
        {"benchmarks/wrapped_angular/volume_effort.py"},
        {"benchmarks/paired_check.py"},
    ],
)
def test_methods_inventory_detects_omissions_even_with_consistent_manifest(repo, omitted):
    root, record = repo
    original = packet.build(root, record(), methods=True)
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(original)) as src, zipfile.ZipFile(out, "w") as dst:
        for item in src.infolist():
            if item.filename in omitted:
                continue
            raw = src.read(item)
            if item.filename == "MANIFEST.json":
                manifest = json.loads(raw)
                manifest["files"] = [r for r in manifest["files"] if r["path"] not in omitted]
                raw = json.dumps(manifest).encode()
            dst.writestr(item, raw)
    with pytest.raises(ValueError, match="scope"):
        packet.packet_index(out.getvalue())


def test_revision_check_reports_scope_mismatch_without_accepting_other_scopes(repo, tmp_path):
    root, record = repo
    revision = record()
    archive = tmp_path / "guide.zip"
    packet.publish(archive, packet.build(root, revision, agenda_only=True))
    args = [
        sys.executable,
        "-IS",
        str(root / "scripts/research_packet.py"),
        "--verify",
        str(archive),
        "--revision",
        revision,
    ]
    for flags, scope in (([], "expanded"), (["--methods"], "methods")):
        result = subprocess.run(args + flags, capture_output=True, text=True, cwd=tmp_path)
        assert result.returncode == 2
        assert f"Cannot verify the {scope}" in result.stderr
        assert "--agenda-only" in result.stderr and "Traceback" not in result.stderr
        assert packet.digest(archive.read_bytes()) not in result.stdout
    report = subprocess.check_output(args + ["--agenda-only"], text=True, cwd=tmp_path)
    assert packet.digest(archive.read_bytes()) in report


def test_previous_edition_without_separate_checkpoint_guide(repo):
    root, record = repo
    prior = root / packet.LIST
    prior.write_text(prior.read_text().replace(packet.CHECKPOINTS + "\n", ""))
    revision = record()
    for options in (dict(agenda_only=True), dict(methods=True), {}):
        body = packet.build(root, revision, **options)
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            assert packet.CHECKPOINTS not in z.namelist()
        assert packet.packet_index(body)[0] == revision


def test_backward_compatibility_before_review_instructions(repo):
    root, record = repo
    prior = root / packet.LIST
    prior.write_text(prior.read_text().replace(packet.REVIEW + "\n", ""))
    revision = record()
    for options in (dict(agenda_only=True), dict(methods=True), {}):
        with zipfile.ZipFile(io.BytesIO(packet.build(root, revision, **options))) as z:
            assert packet.REVIEW not in z.namelist()
            assert packet.REVIEW not in z.read("START-HERE.txt").decode("ascii")
            assert len(packet.members(z)) == len(z.namelist())


def test_support_an_edition_before_separate_design_copies(repo, tmp_path):
    root, record = repo
    prior = root / packet.LIST
    prior.write_text(prior.read_text().replace(packet.DESIGNS + "\n", ""))
    revision = record()
    body = packet.build(root, revision, agenda_only=True)
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        assert packet.DESIGNS not in z.namelist()
        assert packet.DESIGNS not in z.read("START-HERE.txt").decode("ascii")
        copy = tmp_path / "prior"
        z.extractall(copy)
        assert packet.check_directory(copy, body) == len(z.namelist())


@pytest.mark.parametrize(
    "entry,kind",
    [
        (packet.DESIGNS, "design reader"),
        (packet.CHECKPOINTS, "checkpoint guide"),
        (packet.HANDOVER, "handover checker"),
        (packet.CHARTER, "owner charter"),
        (packet.RESEARCH_PLAN, "research plan"),
    ],
)
def test_reject_missing_guidance_where_selected(repo, tmp_path, entry, kind):
    root, record = repo
    body = packet.build(root, record(), agenda_only=True)
    dest = io.BytesIO()
    copy = tmp_path / "current"
    with zipfile.ZipFile(io.BytesIO(body)) as full, zipfile.ZipFile(dest, "w") as short:
        full.extractall(copy)
        for item in full.infolist():
            if item.filename != entry:
                short.writestr(item, full.read(item))
    with pytest.raises(ValueError, match=f"listed {kind}"):
        packet.check_directory(copy, dest.getvalue())


@pytest.mark.parametrize("scope", [{}, {"agenda_only": True}, {"methods": True}])
def test_comparing_a_returned_selection_detects_independent_edits(repo, tmp_path, scope, monkeypatch):
    root, record = repo
    start = record()
    data = packet.build(root, start, **scope)
    old = root / "docs/research/work/volume.md"
    # A cleanly applicable insertion somewhere else must not mask this edit.
    old.write_text(old.read_text() + "\nAn intervening result.\n")
    earlier = root / "docs/research/STUDIES.md"
    earlier.rename(root / "moved.md")
    outside = "docs/research/never-added-to-list.md"
    (root / outside).write_text("Unrelated")
    example = "benchmarks/report_moments.py"
    (root / example).write_bytes(b"Later analysis or incomplete file\x00")
    rev = record()
    assert start != rev
    (root / "AGENTS.md").write_text("Uncommitted instructions")
    calls = []
    command = packet.git

    def tree_only(base, *args):
        assert args[0] in ("ls-tree", "cat-file")
        if args[0] == "cat-file":
            assert args == ("cat-file", "-t", rev)
        else:
            assert "-l" not in args and start not in args
        calls.append(args)
        return command(base, *args)

    monkeypatch.setattr(packet, "git", tree_only)
    source, count, changes = packet.compare(root, data, rev)
    assert source == start and len(calls) == 2 and count > 10
    expected = {"docs/research/work/volume.md": "content changed", "docs/research/STUDIES.md": "absent"}
    if not scope.get("agenda_only"):
        expected[example] = "content changed"
    assert changes == expected
    path = tmp_path / "original.zip"
    path.write_bytes(data)
    delta = [
        sys.executable,
        "-IS",
        str(root / "scripts/research_packet.py"),
        "--verify",
        str(path),
        "--sha256",
        packet.digest(data),
        "--compare-to",
    ]
    same = subprocess.check_output([*delta, start], text=True, cwd=tmp_path)
    assert f"0 of {count} selected paths differ" in same
    run = subprocess.run([*delta, rev], text=True, cwd=tmp_path, capture_output=True)
    assert run.returncode == 1 and f"{len(changes)} of {count} selected paths differ" in run.stdout
    assert "STUDIES.md  absent" in run.stdout and "volume.md  content changed" in run.stdout
    assert outside not in run.stdout and "AGENTS.md" not in run.stdout
    assert all(q not in run.stdout for q in ("An intervening result", "Unrelated", "Later analysis"))
    assert (root / "AGENTS.md").read_text() == "Uncommitted instructions"
    with pytest.raises(ValueError, match="full lowercase"):
        packet.compare(root, data, "HEAD")


def test_compare_with_a_symlink_directory_and_changed_mode(repo, tmp_path):
    root, record = repo
    data = packet.build(root, record(), agenda_only=True)
    old = root / "AGENTS.md"
    old.rename(root / "other.md")
    try:
        old.symlink_to("other.md")
    except OSError:
        pytest.skip("This platform cannot create a test symlink")
    old = root / "docs/research/SESSION.md"
    old.rename(tmp_path / "original")
    old.mkdir()
    (old / "hidden.txt").write_text("Never enumerate the replacement directory.")
    record()

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
            cwd=root,
            text=True,
        ).strip()

    git("update-index", "--chmod=+x", "scripts/research_brief.py")
    rev = git("commit-tree", git("write-tree"), "-m", "Replacement")
    assert packet.compare(root, data, rev)[-1] == {
        "AGENTS.md": "not a regular file",
        "docs/research/SESSION.md": "not a regular file",
        "scripts/research_brief.py": "mode changed",
    }


def test_pair_of_packets_without_checkout_or_git(repo, tmp_path, monkeypatch):
    root, record = repo
    a = record()
    x = packet.build(root, a, methods=True)
    source = root / "docs/research/SHORT.md"
    with source.open("a") as f:
        f.write("\nLater instructions with background material.\n")
    guide = root / "docs/research/work/volume.md"
    guide.chmod(0o755)
    reader = root / "scripts/research_brief.py"
    reader.chmod(0o755)
    with reader.open("a") as f:
        f.write("\nraise SystemExit('must not import')\n")
    b = record()
    y = packet.build(root, b, methods=True)
    assert a != b
    first, second, n, changes = packet.compare_packets(x, y)
    assert first == (a, "methods") and second == (b, "methods")
    assert changes == {
        "docs/research/SHORT.md": "content differs",
        "docs/research/work/volume.md": "mode differs",
        "scripts/research_brief.py": "content and mode differ",
    }
    work = tmp_path / "offline"
    work.mkdir()
    (work / "first.zip").write_bytes(x)
    (work / "second.zip").write_bytes(y)
    tool = work / "check.py"
    tool.write_bytes((packet.ROOT / "scripts/research_packet.py").read_bytes())
    cmd = [
        sys.executable,
        "-IS",
        str(tool),
        "--verify",
        "first.zip",
        "--sha256",
        packet.digest(x),
        "--compare-packet",
    ]
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))

    def call(*args):
        return subprocess.run([*cmd, *args], cwd=work, text=True, capture_output=True)

    test = call("second.zip", packet.digest(y))
    assert test.returncode == 1 and not test.stderr
    assert f"3 of {n} selected paths" in test.stdout
    assert "content and mode differ" in test.stdout and "Later instructions" not in test.stdout
    assert a in test.stdout and b in test.stdout
    identical = call("first.zip", packet.digest(x))
    assert identical.returncode == 0 and f"0 of {n} selected paths" in identical.stdout
    for flags in [
        ["second.zip", packet.digest(x)],
        ["second.zip"],
        ["second.zip", packet.digest(y), "--compare-to", b],
        ["second.zip", packet.digest(y), "--directory", str(root)],
    ]:
        fail = call(*flags)
        assert fail.returncode == 2 and "selected paths" not in fail.stdout
    assert {p.name for p in work.iterdir()} == {"check.py", "first.zip", "second.zip"}


def test_pair_distinguishes_one_sided_selection_from_a_changed_file(repo):
    root, record = repo
    h = record()
    guide = packet.build(root, h, agenda_only=True)
    methods = packet.build(root, h, methods=True)
    full = packet.build(root, h)
    first, second, _, changes = packet.compare_packets(guide, methods)
    assert first == (h, "agenda") and second == (h, "methods")
    assert changes == {name: "second only" for name in packet.METHODS}
    assert packet.compare_packets(methods, guide)[3] == {name: "first only" for name in packet.METHODS}
    assert packet.compare_packets(methods, full)[1] == (h, "expanded")
    # A selected name can appear for the first time in a new list, or drop out.
    path = root / packet.LIST
    old = "benchmarks/paired_isopachs.py"
    new = "benchmarks/polar_sensitivity_demo.py"
    (root / new).write_text("raise SystemExit('do not run')\n")
    path.write_text(path.read_text().replace(old, new))
    h2 = record()
    later = packet.build(root, h2)
    assert packet.compare_packets(full, later)[3] == {
        old: "first only",
        new: "second only",
        packet.LIST: "content differs",
    }
    # New commits can have identical selected source files.
    (root / "docs/research/never-added-to-list.md").write_text("Unselected change")
    h3 = record()
    copy = packet.build(root, h3)
    assert h3 != h2 and copy != later
    assert not packet.compare_packets(later, copy)[3]


def test_pair_checks_actual_source_inventory_in_both_directions(repo):
    root, record = repo
    body = packet.build(root, record(), agenda_only=True)
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        files = [(i, z.read(i)) for i in z.infolist()]
        clean = json.loads(z.read("MANIFEST.json"))

    def corrupt(path, new):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as z:
            for i, raw in files:
                z.writestr(i, new if i.filename == path else raw)
        return stream.getvalue()

    for bad in [
        corrupt("AGENTS.md", b"different"),
        corrupt("REVISION", b"0" * 40),
        corrupt("MANIFEST.json", b"[]"),
        corrupt("MANIFEST.json", json.dumps(dict(clean, scope="history")).encode()),
        corrupt("MANIFEST.json", json.dumps(dict(clean, files=clean["files"][:-1])).encode()),
        corrupt(
            "MANIFEST.json", json.dumps(dict(clean, files=clean["files"] + [clean["files"][0]])).encode()
        ),
    ]:
        for x, y in ((body, bad), (bad, body)):
            with pytest.raises(ValueError, match="scope|manifest"):
                packet.compare_packets(x, y)


def test_pair_validates_declared_scope_without_using_current_agenda(repo):
    root, record = repo
    rev = record()
    agenda = packet.build(root, rev, agenda_only=True)
    methods = packet.build(root, rev, methods=True)
    expanded = packet.build(root, rev)

    def relabel(body, scope):
        out = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(body)) as old, zipfile.ZipFile(out, "w") as new:
            for i in old.infolist():
                raw = old.read(i)
                if i.filename == "MANIFEST.json":
                    raw = json.dumps(dict(json.loads(raw), scope=scope)).encode()
                new.writestr(i, raw)
        return out.getvalue()

    for body, claim in (
        (methods, "agenda"),
        (agenda, "methods"),
        (expanded, "methods"),
        (methods, "expanded"),
        (expanded, "agenda"),
    ):
        with pytest.raises(ValueError, match="scope"):
            packet.compare_packets(agenda, relabel(body, claim))

    # A reduced edition can predate more studies and a separate review page.
    names = (root / packet.LIST).read_text().splitlines()
    keep = [x for x in names if x not in (packet.REVIEW, packet.DESIGNS)]
    (root / packet.LIST).write_text("\n".join(keep) + "\n")
    other = packet.build(root, record(), agenda_only=True)
    assert packet.compare_packets(agenda, other)[3] == {
        packet.LIST: "content differs",
        packet.DESIGNS: "first only",
        packet.REVIEW: "first only",
    }
