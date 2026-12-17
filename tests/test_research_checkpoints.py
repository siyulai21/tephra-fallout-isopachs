"""Fictitious histories only. Check a protocol, an independent research note and a later amendment."""

import csv
from hashlib import sha256
import io
import json
import shutil
import subprocess
import sys

import pytest

from scripts import research_checkpoints, research_history
from scripts.research_brief import REGISTER
from scripts.research_history import recover, verified

PLAN = "comparisons/example/PLAN.md"
EXAMPLE = "work/Station Ω, stage [1].txt"
REGISTER_PATH = "docs/research/study-register.csv"
TOPIC = "docs/research/work/example.md"
SAMPLE = b"Preliminary note. Only the first unit was verified.\n"


def git(root, *args):
    cmd = [
        "git",
        "-c",
        "user.name=Test",
        "-c",
        "user.email=t@example.org",
        "-c",
        "commit.gpgsign=false",
        *args,
    ]
    return subprocess.check_output(cmd, cwd=root).strip().decode("utf-8")


def save(root, files, message):
    for name, data in files.items():
        p = root / name
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(data)
    git(root, "add", "--", *files)
    git(root, "commit", "-qm", message)
    return git(root, "rev-parse", "HEAD")


def listing(**tips):
    return "".join(f"{v}\trefs/heads/{name}\n" for name, v in tips.items()).encode("ascii")


def table(header, *rows):
    buf = io.StringIO(newline="")
    csv.writer(buf).writerows([header, *rows])
    return buf.getvalue().encode("utf-8")


def checkpoint(rev, path=EXAMPLE, oid=""):
    return table(("revision", "path", "blob"), (rev, path, oid))


@pytest.fixture
def history(tmp_path):
    git(tmp_path, "init", "-qb", "main")
    body = b"Specify the comparison before looking at the results.\n"
    plan = save(tmp_path, {PLAN: body}, "design")
    topic = (
        f"# Where did the calculation stop?\n\nReviewed 2026-12-14 UTC at `{plan}`.\n\n"
        "> Read the handover first.\n\n## Evidence\n\n[Design](../../../comparisons/example/PLAN.md)\n\n"
        "## Next test\n\nCheck the first unit.\n\n## Decision\n\nKeep the second sealed.\n\n"
        "## Recovery\n\nUse an independent calculation.\n"
    ).encode()
    notes = {
        "AGENTS.md": b"Instructions.\n",
        "docs/research/SESSION.md": b"Prepare.\n",
        "docs/research/README.md": b"[Review](work/example.md)\n",
        "docs/research/WORKFLOW.md": b"Protect private observations.\n",
        TOPIC: topic,
        REGISTER_PATH: table(REGISTER, ("example", "Test", plan, PLAN, sha256(body).hexdigest(), "Check.")),
    }
    shared = save(tmp_path, notes, "standing guidance")
    git(tmp_path, "switch", "-qc", "study")
    step = save(tmp_path, {EXAMPLE: SAMPLE}, "first checkpoint")
    oid = git(tmp_path, "rev-parse", f"{step}:{EXAMPLE}")
    return shared, step, oid


def test_retained_does_not_require_current_bytes(tmp_path, history):
    main, old, oid = history
    latest = save(tmp_path, {EXAMPLE: b"New interpretation.\n"}, "revise")
    (tmp_path / EXAMPLE).write_bytes(b"unrelated edit")
    report = recover(
        tmp_path,
        listing(main=main, study=latest, other=old),
        against="main",
        checkpoints=checkpoint(old, oid=oid),
    )
    assert verified(report) and report["guidance"]["revision"] == main
    (row,) = report["checkpoints"]
    assert row["tip_paths"] == {"study": "different blob", "other": "same blob"}
    assert row["blob"] == oid and row["state"] == "blob located"
    # The original survives in the local object store, but the available
    # branch list no longer supports it. The plan still passes.
    changed = listing(main=main, study=main, unknown="b" * 40)
    assert verified(recover(tmp_path, changed))
    missing = recover(tmp_path, changed, checkpoints=checkpoint(old), against="main")
    assert missing["unexamined"] == ["unknown"]
    assert all(r["verified"] for r in missing["entries"]) and missing["guidance"]["verified"]
    (row,) = missing["checkpoints"]
    assert row["state"] == "blob located" and not row["tips"]
    assert not verified(missing)


def test_fresh_single_branch_does_not_have_checkpoint(tmp_path, history):
    main, old, _ = history
    other = tmp_path / "fresh"
    git(
        tmp_path,
        "clone",
        "-q",
        "--single-branch",
        "--no-local",
        "--branch",
        "main",
        str(tmp_path),
        str(other),
    )
    report = recover(other, listing(main=main), against="main", checkpoints=checkpoint(old))
    assert report["guidance"]["verified"] and not verified(report)
    assert report["checkpoints"][0]["state"] == "missing commit"
    assert verified(recover(other, listing(main=main), against="main"))


def test_unexamined_edition_is_not_current(tmp_path, history):
    main, old, _ = history
    result = recover(tmp_path, listing(main=main, study=old, later="c" * 40), against="later")
    assert result["guidance"]["state"] == "missing commit" and not verified(result)
    with pytest.raises(ValueError, match="absent"):
        recover(tmp_path, listing(main=main), against="unknown")


@pytest.mark.parametrize(
    "name",
    [
        "AGENTS.md",
        "docs/research/CHARTER.md",
        "docs/research/PLAN.md",
        "docs/research/SESSION.md",
        "docs/research/WORKFLOW.md",
        "docs/research/CHECKPOINTS.md",
        TOPIC,
        "docs/research/README.md",
        "docs/research/field-candidates.json",
    ],
)
def test_selected_edition_uses_working_input_bytes(tmp_path, history, name):
    main, old, oid = history
    p = tmp_path / name
    p.write_bytes((p.read_bytes() if p.exists() else b"") + b"\n")
    report = recover(
        tmp_path, listing(main=main, study=old), topic="example", against="main", checkpoints=checkpoint(old)
    )
    assert report["checkpoints"][0]["verified"]
    assert not verified(report)
    assert [r["path"] for r in report["guidance"]["files"] if r["state"] != "matches"] == [name]


@pytest.mark.parametrize("name", ["docs/research/CHARTER.md", "docs/research/PLAN.md"])
def test_guidance_editions_and_missing_working_copy(tmp_path, history, name):
    before, _, _ = history
    assert verified(recover(tmp_path, listing(main=before), against="main"))
    current = save(tmp_path, {name: b"Review the evidence.\n"}, "add research guidance")
    tips = listing(main=current)
    assert verified(recover(tmp_path, tips, against="main"))

    def check_mismatch(state):
        report = recover(tmp_path, tips, against="main")
        assert not verified(report)
        mismatches = [row for row in report["guidance"]["files"] if row["state"] != "matches"]
        assert mismatches == [{"path": name, "state": state}]

    path = tmp_path / name
    path.write_bytes(b"Earlier instructions.\n")
    check_mismatch("different bytes")
    path.rename(tmp_path / "old-guidance")
    check_mismatch("no regular working file")


def test_later_amendment_on_another_tip(tmp_path, history):
    main, old, _ = history
    row = (tmp_path / REGISTER_PATH).read_bytes()
    sooner = listing(main=main, study=old)
    change = b"Keep skipped observations separate.\n"
    amended = save(tmp_path, {PLAN: change}, "the amendment")
    updated = row + table(("example", "Amendment", amended, PLAN, sha256(change).hexdigest(), "Repeat."))
    fresh = save(tmp_path, {REGISTER_PATH: updated}, "revised register")
    later = listing(main=fresh, study=old)
    assert len(recover(tmp_path, later)["entries"]) == 3
    (tmp_path / REGISTER_PATH).write_bytes(row)
    assert verified(recover(tmp_path, sooner, against="main"))
    assert verified(recover(tmp_path, later))
    tested = recover(tmp_path, later, against="main", checkpoints=checkpoint(old))
    assert not verified(tested) and len(tested["entries"]) == 2
    assert tested["checkpoints"][0]["verified"]
    assert any(
        x["path"] == REGISTER_PATH and x["state"] == "different bytes" for x in tested["guidance"]["files"]
    )


def test_wrong_kind_wrong_name_and_unexpected_id(tmp_path, history):
    _, step, oid = history
    path = tmp_path / "shortcut"
    path.symlink_to(EXAMPLE)
    git(tmp_path, "add", "shortcut")
    git(tmp_path, "commit", "-qm", "symbolic")
    latest = git(tmp_path, "rev-parse", "HEAD")
    wrong = [
        (latest, "shortcut", ""),
        (step, "work", ""),
        (step, "work/*.txt", ""),
        (step, EXAMPLE, "0" * 40),
    ]
    ask = table(("revision", "path", "blob"), *wrong, (latest, EXAMPLE, oid))
    check = recover(tmp_path, listing(x=latest), checkpoints=ask)
    assert not verified(check) and check["checkpoints_sha256"] == sha256(ask).hexdigest()
    assert [r["state"] for r in check["checkpoints"]] == [
        "not a regular file",
        "not a regular file",
        "absent path",
        "unexpected blob",
        "blob located",
    ]


def test_blob_missing_with_tree_intact(tmp_path, history):
    _, step, oid = history
    loose = tmp_path / ".git" / "objects" / oid[:2] / oid[2:]
    loose.rename(tmp_path / "detached-blob")
    report = recover(tmp_path, listing(main=step), checkpoints=checkpoint(step))
    (row,) = report["checkpoints"]
    assert not verified(report) and row["state"] == "blob unavailable"
    assert row["tips"] == ["main"] and row["blob"] == oid


def test_metadata_only_no_filters_replacement_or_checkout(tmp_path, history, monkeypatch):
    main, step, oid = history
    git(tmp_path, "replace", main, step)
    calls = []
    real = research_checkpoints.git

    def audit(root, *args, **kwargs):
        calls.append((args, kwargs.get("data", b"")))
        return real(root, *args, **kwargs)

    monkeypatch.setattr(research_checkpoints, "git", audit)
    (tmp_path / EXAMPLE).rename(tmp_path / "somewhere-else")
    requested = checkpoint(step)
    lost = recover(tmp_path, listing(main=main), checkpoints=requested)
    assert not verified(lost) and not lost["checkpoints"][0]["tips"]
    report = recover(tmp_path, listing(main=main, study=step), checkpoints=requested)
    assert verified(report) and report["checkpoints"][0]["blob"] == oid
    assert calls
    assert all(
        args[0] == "ls-tree"
        or (args[0] == "cat-file" and args[1].startswith("--batch-check=") and data == (oid + "\n").encode())
        for args, data in calls
    )


def test_agenda_symlinks_do_not_match(tmp_path, history):
    _, step, _ = history
    session = tmp_path / "docs/research/SESSION.md"
    session.rename(tmp_path / "outside")
    session.symlink_to(tmp_path / "outside")
    assert not verified(recover(tmp_path, listing(main=step), against="main"))
    register = tmp_path / REGISTER_PATH
    register.rename(tmp_path / "real-register")
    register.symlink_to(tmp_path / "real-register")
    with pytest.raises(ValueError, match="register"):
        recover(tmp_path, listing(main=step), against="main")


def test_shallow_cut_keeps_later_header_without_manufacturing_support(tmp_path, history):
    _, step, _ = history
    latest = save(tmp_path, {EXAMPLE: b"Later checkpoint.\n"}, "a later step")
    (tmp_path / ".git/shallow").write_text(latest + "\n")
    report = recover(tmp_path, listing(main=latest), checkpoints=checkpoint(step))
    assert report["shallow"] and report["checkpoints"][0]["state"] == "blob located"
    assert not report["checkpoints"][0]["verified"]


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/note",
        "../file",
        "a/./b",
        ".git/HEAD",
        "a/../b",
        "./a",
        "a//b",
        "a\\b",
        "a:b",
        "a\x00b",
        "title\nnext",
        "a/ b",
        " a",
        "a/",
        "a\tb",
    ],
)
def test_bad_path(path):
    with pytest.raises(ValueError):
        research_checkpoints.parse(checkpoint("a" * 40, path))


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"revision,path,blob\n",
        b"revision,path,blob\n\n",
        b"revision,path\n",
        checkpoint("a" * 39),
        checkpoint("a" * 40, oid="f" * 64),
        table(("revision", "path", "blob"), ("a" * 40, "exact", ""), ("a" * 40, "exact", "c" * 40)),
    ],
)
def test_invalid_selection(raw):
    with pytest.raises(ValueError):
        research_checkpoints.parse(raw)


@pytest.mark.parametrize("standalone", [True, False])
def test_private_cli(tmp_path, history, standalone):
    main, old, oid = history
    dest = tmp_path / "scripts"
    dest.mkdir()
    for name in ("research_brief", "research_history", "research_checkpoints"):
        shutil.copyfile(research_history.ROOT / "scripts" / (name + ".py"), dest / (name + ".py"))
    heads = tmp_path / "heads.txt"
    marks = tmp_path / "selection.csv"
    heads.write_bytes(listing(main=main, study=old))
    marks.write_bytes(checkpoint(old))

    def run(*args):
        cmd = (
            ["-ISB", str(dest / "research_history.py")]
            if standalone
            else ["-SB", "-m", "scripts.research_history"]
        )
        return subprocess.run(
            [
                sys.executable,
                *cmd,
                "--heads",
                str(heads),
                "--against",
                "main",
                "--checkpoints",
                str(marks),
                *args,
            ],
            capture_output=True,
            text=True,
            cwd=tmp_path.parent if standalone else tmp_path,
        )

    trusted_heads = sha256(heads.read_bytes()).hexdigest()
    trusted_selection = sha256(marks.read_bytes()).hexdigest()
    p = run("--heads-sha256", trusted_heads, "--checkpoints-sha256", trusted_selection)
    assert run("--heads-sha256", "0" * 64).returncode == 2
    assert run("--checkpoints-sha256", "0" * 64).returncode == 2
    assert p.returncode == 0 and EXAMPLE not in p.stdout and oid not in p.stdout
    assert "Standing inputs" in p.stdout and "Checkpoint 1" in p.stdout
    graph = copy_history(tmp_path)
    assert run("--graph", str(tmp_path)).returncode == 2
    assert run("--graph", str(graph), "--heads-sha256", "0" * 64).returncode == 2
    separate = run("--graph", str(graph), "--json")
    assert separate.returncode == 0
    private = json.loads(separate.stdout)
    assert verified(private) and private["graph"]["missing_in_checkout"] == []
    assert "separate bare repository" in run("--graph", str(graph)).stdout
    heads.write_bytes(listing(main=main))
    stale = run("--json")
    assert stale.returncode == 1
    result = json.loads(stale.stdout)
    assert result["checkpoints"][0]["path"] == EXAMPLE and not verified(result)
    assert SAMPLE.decode().strip() not in str(result)
    marks.write_bytes(b"bad input")
    assert run().returncode == 2


def test_directory_in_place_of_guidance_is_not_a_match(tmp_path, history):
    _, step, _ = history
    folder = "docs/research/work/extra.md"
    optional = "docs/research/DECISIONS.md"
    later = save(tmp_path, {folder + "/note": b"One", optional + "/note": b"Two"}, "directories")
    git(tmp_path, "switch", "--detach", "-q", step)
    report = recover(tmp_path, listing(main=later), against="main")
    missing = [
        item["path"]
        for item in report["guidance"]["files"]
        if item["state"] == "not a regular file at selected tip"
    ]
    assert sorted(missing) == [optional, folder] and not verified(report)


@pytest.mark.parametrize(
    "name",
    [
        "a.*",
        ".x",
        "a/",
        "a//b",
        "a..b",
        "a@{b",
        "name]~",
        "name.",
        "a/.b",
        "a/b.lock/c",
        "a\\b",
        "a:b",
        "a\rb",
        "a[b",
    ],
)
def test_invalid_ref_format(name):
    with pytest.raises(ValueError):
        research_history.parse_heads(listing(**{name: "a" * 40}))


def test_cut_at_an_ambiguous_suffix():
    row = listing(maintopic="b" * 40)
    with pytest.raises(ValueError, match="newline"):
        research_history.parse_heads(row[:-6])
    with pytest.raises(ValueError, match="newline"):
        research_checkpoints.parse(checkpoint("b" * 40, "x", "a" * 40)[:-42])
    assert research_history.parse_heads(row.replace(b"\n", b"\r\n")) == {"maintopic": "b" * 40}


def test_whole_record_truncation_requires_a_trusted_digest(tmp_path):
    raw = listing(main="a" * 40, topic="b" * 40)
    file = tmp_path / "listing"
    file.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    assert research_history.read_input(file, digest, "heads") == raw
    file.write_bytes(raw.splitlines(keepends=True)[0])
    # The first complete row is itself a valid listing.
    assert research_history.parse_heads(file.read_bytes()) == {"main": "a" * 40}
    with pytest.raises(ValueError, match="SHA-256"):
        research_history.read_input(file, digest, "heads")
    with pytest.raises(ValueError, match="Missing"):
        research_history.read_input(None, digest, "checkpoints")


def copy_history(root, *, only_commits=True):
    # Make a local, separate store. No refs are needed to walk a supplied snapshot.
    dest = root / "private history.git"
    git(root, "init", "-q", "--bare", str(dest))
    revisions = git(root, "rev-list", "--all").splitlines()
    if not only_commits:
        revisions = [s.split()[0] for s in git(root, "rev-list", "--objects", "--all").splitlines()]
    for oid in revisions:
        kind = git(root, "cat-file", "-t", oid)
        raw = subprocess.check_output(["git", "cat-file", kind, oid], cwd=root)
        assert store_object(dest, kind, raw) == oid
    return dest


def store_object(repo, kind, raw):
    return (
        subprocess.check_output(
            ["git", f"--git-dir={repo}", "hash-object", "-w", "-t", kind, "--stdin"],
            cwd=repo,
            input=raw,
        )
        .strip()
        .decode()
    )


def later_commit(graph, *parents):
    # A well-formed commit with no accessible tree, as in a tree:0 history.
    start = "tree " + "f" * 40 + "\n" + "".join(f"parent {p}\n" for p in parents)
    identity = "T <t@example.org> 1000000000 +0000\n"
    raw = f"{start}author {identity}committer {identity}\nA later edition.\n".encode()
    return store_object(graph, "commit", raw)


def test_separate_commit_history_adds_branches_but_does_not_invent_files(tmp_path, history, monkeypatch):
    main, old, oid = history
    graph = copy_history(tmp_path)
    newer = later_commit(graph, main, old)
    # Two names on one tip absent from the checkout. The second parent retains the note.
    heads = listing(main=main, first=newer, other=newer)
    opts = dict(against="main", checkpoints=checkpoint(old, oid=oid))
    initial = recover(tmp_path, heads, **opts)
    assert initial["unexamined"] == ["first", "other"] and not verified(initial)
    assert git(graph, "for-each-ref") == ""
    assert set(git(graph, "cat-file", "--batch-all-objects", "--batch-check=%(objecttype)").split()) == {
        "commit"
    }
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "safe.bareRepository")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "explicit")
    found = recover(tmp_path, heads, graph=graph, **opts)
    assert verified(found) and found["unexamined"] == []
    assert found["graph"]["missing_in_checkout"] == initial["unexamined"]
    assert all(x["tips"] == ["first", "main", "other"] for x in found["entries"])
    note = found["checkpoints"][0]
    assert note["tips"] == ["first", "other"]
    assert note["tip_paths"] == {"first": "tree unavailable", "other": "tree unavailable"}
    assert note["blob"] == oid
    assert not verified(recover(tmp_path, heads, against="first", graph=graph))
    missing = recover(tmp_path, heads, checkpoints=checkpoint(newer), graph=graph)
    assert missing["checkpoints"][0]["state"] == "missing commit" and not verified(missing)


@pytest.mark.parametrize("which", ["commit", "design", "checkpoint"])
def test_graph_never_supplies_local_evidence(tmp_path, history, which):
    main, old, oid = history
    plan = git(tmp_path, "rev-parse", main + "^")
    graph = copy_history(tmp_path, only_commits=False)
    target = {"commit": plan, "design": git(tmp_path, "rev-parse", plan + ":" + PLAN), "checkpoint": oid}[
        which
    ]
    loose = tmp_path / ".git/objects" / target[:2] / target[2:]
    loose.rename(tmp_path / "set aside")
    report = recover(tmp_path, listing(later=old), checkpoints=checkpoint(old), graph=graph)
    assert not verified(report)
    assert all(x["tips"] == ["later"] for x in report["entries"])
    if which == "commit":
        assert all(x["state"] == "missing commit" for x in report["entries"])
    if which == "design":
        assert report["entries"][1]["state"] == "tree or blob unavailable"
    if which == "checkpoint":
        assert report["checkpoints"][0]["state"] == "blob unavailable"


def test_separate_history_does_not_fall_back_to_the_checkout(tmp_path, history):
    main, old, oid = history
    graph = copy_history(tmp_path)
    heads = listing(main=main, later=old)
    with pytest.raises(ValueError, match="bare"):
        recover(tmp_path, heads, graph=tmp_path / ".git")
    with pytest.raises(ValueError, match="bare"):
        recover(tmp_path, heads, graph=graph / "objects")
    with pytest.raises(ValueError, match="tip commits"):
        recover(tmp_path, heads + listing(bad="c" * 40), graph=graph)
    wrong_type = store_object(graph, "blob", b"x")
    with pytest.raises(ValueError, match="Expected a commit"):
        recover(tmp_path, listing(main=wrong_type), graph=graph)
    broken = later_commit(graph, main, "3" * 40)
    with pytest.raises(ValueError, match="parent history"):
        recover(tmp_path, listing(main=broken), graph=graph)
    (graph / "shallow").write_text(old + "\n")
    with pytest.raises(ValueError, match="bare"):
        recover(tmp_path, heads, graph=graph)


def test_separate_history_uses_only_supplied_ids_and_real_parents(tmp_path, history):
    main, old, oid = history
    graph = copy_history(tmp_path)
    git(graph, "update-ref", "refs/heads/main", old)
    git(graph, "replace", main, old)
    (graph / "info/grafts").write_text(f"{main} {old}\n")
    report = recover(tmp_path, listing(main=main), graph=graph, checkpoints=checkpoint(old))
    assert not verified(report) and report["checkpoints"][0]["tips"] == []
    (tmp_path / ".git/shallow").write_text(old + "\n")
    local = recover(tmp_path, listing(example=old))
    assert not verified(local) and local["shallow"]
    full = recover(tmp_path, listing(example=old), graph=graph)
    assert verified(full) and full["shallow"]
