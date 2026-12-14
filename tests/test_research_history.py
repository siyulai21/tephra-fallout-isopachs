"""Use manufactured history. No upstream request, source files or numerical dependencies."""

import csv
from hashlib import sha256
import json
import shutil
import subprocess
import sys

import pytest

from scripts.research_brief import REGISTER
from scripts.research_history import ROOT, parse_heads, recover


DOC = "data/audits/example/DESIGN.md"
BODY = b"Predict the direction before looking at the results.\n"


def git(root, *args):
    return (
        subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=t@example.org",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            cwd=root,
        )
        .strip()
        .decode()
    )


def branch(oid, name="main"):
    return f"{oid}\trefs/heads/{name}\n".encode()


def setup(root):
    git(root, "init", "-q", "-b", "main")
    git(root, "commit", "--allow-empty", "-qm", "start")
    baseline = git(root, "rev-parse", "HEAD")
    git(root, "switch", "-qc", "proposal")
    design = root / DOC
    design.parent.mkdir(parents=True)
    design.write_bytes(BODY)
    git(root, "add", DOC)
    git(root, "commit", "-qm", "Freeze a design before observations")
    revision = git(root, "rev-parse", "HEAD")
    path = root / "docs/research"
    (path / "work").mkdir(parents=True)
    (path / "README.md").write_text("[Example](work/test.md)\n")
    (path / "work/test.md").write_text(
        f"# Does a change travel?\n\nReviewed 2026-12-14 UTC at `{baseline}`.\n\n"
        "## Evidence\n\n[Data](../../../missing.md)\n\n"
        "## Next test\n\nReview the control.\n\n"
        "## Decision\n\nInvestigate either direction.\n\n"
        "## Recovery\n\nCompare two previous designs.\n"
    )
    register(root, revision)
    return baseline, revision


def register(root, rev, digest=None):
    with (root / "docs/research/study-register.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(REGISTER)
        writer.writerow(["test", "Trial", rev, DOC, digest or sha256(BODY).hexdigest(), "Compare."])


def test_branch_lost_even_though_path_present(tmp_path):
    base, design = setup(tmp_path)
    # The working tree and objects still hold the study. The supplied heads do not.
    report = recover(tmp_path, branch(base))
    review, plan = report["entries"]
    assert review["verified"]
    assert plan["state"] == "matches" and not plan["tips"] and not plan["verified"]
    # A known alternative and two branch names for the same tip.
    heads = branch(base) + branch(design, "one") + branch(design, "copy") + branch("e" * 40, "later")
    report = recover(tmp_path, heads, topic="test")
    review, plan = report["entries"]
    assert report["unexamined"] == ["later"] and report["heads_sha256"] == sha256(heads).hexdigest()
    assert plan["tips"] == ["copy", "one"] and review["tips"] == ["copy", "main", "one"]
    assert plan["verified"]
    with pytest.raises(ValueError, match="topic"):
        recover(tmp_path, heads, topic="unknown")


def test_second_parent_and_amended_path_preserve_original(tmp_path):
    base, design = setup(tmp_path)
    path = tmp_path / DOC
    path.write_text("Revised later.\n")
    git(tmp_path, "commit", "-qam", "amend")
    git(tmp_path, "switch", "-q", "main")
    git(tmp_path, "commit", "--allow-empty", "-qm", "other work")
    git(tmp_path, "merge", "--no-ff", "-qm", "integrate", "proposal")
    top = git(tmp_path, "rev-parse", "HEAD")
    assert git(tmp_path, "rev-parse", "HEAD^2^") == design
    path.write_text("Uncommitted change.\n")
    report = recover(tmp_path, branch(top))
    assert all(x["verified"] and x["tips"] == ["main"] for x in report["entries"])
    register(tmp_path, top)
    _, plan = recover(tmp_path, branch(top))["entries"]
    assert plan["state"] == "digest mismatch" and not plan["verified"]
    register(tmp_path, base)
    _, plan = recover(tmp_path, branch(top))["entries"]
    assert plan["state"] == "absent path" and not plan["verified"]


def test_no_remote_inference_from_unknown_tip_or_missing_commit(tmp_path):
    base, design = setup(tmp_path)
    report = recover(tmp_path, branch("b" * 40))
    assert report["unexamined"] == ["main"] and not any(x["verified"] for x in report["entries"])
    register(tmp_path, "a" * 40)
    _, plan = recover(tmp_path, branch(design))["entries"]
    assert plan["state"] == "missing commit" and not plan["verified"]
    oid = git(tmp_path, "rev-parse", design + ":" + DOC)
    with pytest.raises(ValueError, match="commit"):
        recover(tmp_path, branch(oid))


def test_replacement_and_graft_cannot_manufacture_ancestry(tmp_path):
    base, design = setup(tmp_path)
    git(tmp_path, "replace", base, design)
    (tmp_path / ".git/info/grafts").write_text(f"{base} {design}\n")
    report = recover(tmp_path, branch(base))
    review, plan = report["entries"]
    assert review["verified"] and not plan["verified"] and plan["tips"] == []


def test_skip_committed_symbolic_link_even_if_hash_matches(tmp_path):
    setup(tmp_path)
    name = tmp_path / DOC
    name.unlink()
    name.symlink_to("another-plan")
    git(tmp_path, "commit", "-qam", "change object type")
    revision = git(tmp_path, "rev-parse", "HEAD")
    register(tmp_path, revision, sha256(b"another-plan").hexdigest())
    _, plan = recover(tmp_path, branch(revision))["entries"]
    assert plan["state"] == "not a regular design" and not plan["verified"]


def test_shallow_history_does_not_claim_inaccessible_parent(tmp_path):
    _, design = setup(tmp_path)
    (tmp_path / ".git/shallow").write_text(design + "\n")
    report = recover(tmp_path, branch(design))
    first, last = report["entries"]
    assert report["shallow"]
    assert first["state"] == "commit found" and not first["verified"] and last["verified"]


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"--all",
        b"---\trefs/heads/one",
        b"f" * 40 + b"\trefs/tags/tag",
        branch("c" * 40) * 2,
        branch("d" * 40, "two words"),
        branch("d" * 40, ""),
    ],
)
def test_reject_invalid_head_list(raw):
    with pytest.raises(ValueError):
        parse_heads(raw)


def test_offline_cli_and_absent_checkout(tmp_path):
    base, design = setup(tmp_path)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("research_history.py", "research_brief.py"):
        shutil.copyfile(ROOT / "scripts" / name, scripts / name)
    heads = tmp_path / "snapshot"

    def run(listing, exit_code):
        heads.write_bytes(listing)
        res = subprocess.run(
            [sys.executable, "-BS", "-m", "scripts.research_history", "--heads", str(heads), "--json"],
            capture_output=True,
            text=True,
            cwd=tmp_path,
        )
        assert res.returncode == exit_code, res.stderr
        standalone = subprocess.run(
            [sys.executable, "-IS", str(scripts / "research_history.py"), "--heads", str(heads), "--json"],
            capture_output=True,
            text=True,
            cwd=tmp_path.parent,
        )
        assert standalone.returncode == exit_code, standalone.stderr
        assert json.loads(standalone.stdout) == json.loads(res.stdout)
        return json.loads(res.stdout)

    assert run(branch(design), 0)["entries"][1]["verified"]
    assert not run(branch(base), 1)["entries"][1]["verified"]
    export = tmp_path / "export"
    export.mkdir()
    with pytest.raises(ValueError, match="checkout"):
        recover(export, branch(base))


def test_focus_includes_verified_cross_topic_file(tmp_path):
    base, design = setup(tmp_path)
    path = tmp_path / "docs/research"
    (path / "README.md").write_text("[Example](work/test.md) [Other](work/other.md)\n")
    link = f"https://github.com/siyulai21/tephra-fallout-isopachs/blob/{design}/{DOC}"
    (path / "work/other.md").write_text(
        (path / "work/test.md").read_text() + f"\n[Correction]({link}#section)\n"
    )
    with_ref = recover(tmp_path, branch(design), topic="other")
    review, study = with_ref["entries"]
    assert review["topic"] == "other" and review["verified"]
    assert study["topic"] == "test" and study["verified"] and study["revision"] == design
    without = recover(tmp_path, branch(base), topic="other")
    assert not without["entries"][1]["verified"]
    all_items = recover(tmp_path, branch(design))
    assert len(all_items["entries"]) == 3


def test_exact_protocol_recovery_from_export(tmp_path):
    from scripts import research_designs as designs

    root = tmp_path / "source"
    root.mkdir()
    base, original = setup(root)
    # Retain two revisions at the same path and leave untracked neighbours.
    newer = b"Keep the stopped run. Check the changed tolerance.\n"
    (root / DOC).write_bytes(newer)
    git(root, "add", DOC)
    git(root, "commit", "-qm", "Amend protocol")
    amendment = git(root, "rev-parse", "HEAD")
    with (root / "docs/research/study-register.csv").open("a", newline="") as f:
        csv.writer(f).writerow(
            ["test", "Amendment", amendment, DOC, sha256(newer).hexdigest(), "Only this tolerance."]
        )
    (root / DOC).write_bytes(b"Never copy an uncommitted edit")
    (root / DOC).with_name("outcomes.csv").write_bytes(b"Never requested")
    dest = tmp_path / "private"
    plans = designs.selected(root, "test")
    assert designs.save(root, dest, plans) == len(BODY) + len(newer)
    assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()) == sorted(
        [original + "/" + DOC, amendment + "/" + DOC]
    )
    assert (dest / original / DOC).read_bytes() == BODY and (dest / amendment / DOC).read_bytes() == newer
    with pytest.raises(FileExistsError):
        designs.save(root, dest, plans)
    with pytest.raises(ValueError, match="Unknown"):
        designs.selected(root, "other")

    # A later session can check a supplied folder without Git, history or the source checkout.
    exported = tmp_path / "export"
    shutil.copytree(root / "docs", exported / "docs")
    (exported / "scripts").mkdir()
    for name in ("research_brief.py", "research_designs.py"):
        shutil.copyfile(ROOT / "scripts" / name, exported / "scripts" / name)

    def run(code):
        p = subprocess.run(
            [
                sys.executable,
                "-IS",
                str(exported / "scripts/research_designs.py"),
                "--verify",
                str(dest),
                "--topic",
                "test",
            ],
            env={"PATH": ""},
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert p.returncode == code, p.stderr
        return p.stdout + p.stderr

    assert "2 registered designs verified" in run(0)
    (dest / "ignored.csv").write_text("not selected")
    assert "Extra files" in run(0)
    item = dest / original / DOC
    item.write_bytes(newer)
    assert "Wrong digest" in run(2)
    item.rename(tmp_path / "move")
    assert "Missing regular file" in run(2)
    other = tmp_path / "other"
    other.write_bytes(BODY)
    try:
        item.symlink_to(other)
    except OSError:
        pytest.skip("No symbolic links")
    assert "Symbolic link" in run(2)


def test_recovery_requires_consistent_commit_path_and_digest(tmp_path):
    from scripts import research_designs as designs
    from dataclasses import replace

    base, design = setup(tmp_path)
    (plan,) = designs.selected(tmp_path)
    dest = tmp_path / "unused"
    for change in [
        {"revision": base},
        {"revision": "1" * 40},
        {"revision": git(tmp_path, "rev-parse", design + ":" + DOC)},
        {"sha256": "e" * 64},
        {"design": "data/audits/example/UNLISTED.md"},
    ]:
        with pytest.raises(ValueError):
            designs.save(tmp_path, dest, [plan, replace(plan, **change)])
        assert not dest.exists()

    try:
        link = (tmp_path / DOC).with_name("LINK.md")
        link.symlink_to("DESIGN.md")
    except OSError:
        pytest.skip("No symbolic links")
    git(tmp_path, "add", str(link.relative_to(tmp_path)))
    git(tmp_path, "commit", "-qm", "A symbolic link is not an independent source")
    head = git(tmp_path, "rev-parse", "HEAD")
    wrong = replace(
        plan,
        design=link.relative_to(tmp_path).as_posix(),
        revision=head,
        sha256=sha256(b"DESIGN.md").hexdigest(),
    )
    with pytest.raises(ValueError, match="not a regular design"):
        designs.save(tmp_path, dest, [wrong])
    assert not dest.exists()


@pytest.mark.parametrize(
    "pattern",
    [
        '(URL "Budget correction")',
        "(URL#proof 'Read the proof')",
        '( <URL#entry>  "Check the missing (older) plan" )',
        "(\n URL\n (Scope)\n)",
        "(<URL>)",
        "[plan]\n\n[plan]: URL#check",
        "[plan]\n\n[plan]:URL",
        "[plan]\n\n[plan]: <URL> 'Amendment'",
        "\nURL.",
        " `URL`",
        r'(URL "Check the \"stopped\" test")',
    ],
)
def test_titles_cannot_hide_a_required_amendment(tmp_path, pattern):
    from scripts import research_designs as designs

    base, design = setup(tmp_path)
    path = tmp_path / "docs/research"
    (path / "README.md").write_text("[Example](work/test.md) [Other](work/other.md)\n")
    link = f"https://github.com/siyulai21/tephra-fallout-isopachs/blob/{design}/{DOC}"
    other = (path / "work/test.md").read_text() + "\n[Correction]" + pattern.replace("URL", link)
    (path / "work/other.md").write_text(other + "\n")
    # Having the design for the selected topic must not mask the absence of its amendment.
    own = "data/audits/example/LOCAL.md"
    with (path / "study-register.csv").open("a", newline="") as stream:
        csv.writer(stream).writerow(["other", "Local", base, own, sha256(BODY).hexdigest(), "Check."])
    copy = tmp_path / "copies"
    plans = designs.selected(tmp_path, "other")
    assert {p.revision for p in plans} == {base, design}
    history = recover(tmp_path, branch(base), topic="other")
    assert any(review["revision"] == design and not review["verified"] for review in history["entries"])
    (copy / base / own).parent.mkdir(parents=True)
    (copy / base / own).write_bytes(BODY)
    with pytest.raises(ValueError, match="Missing regular file"):
        designs.verify(copy, plans)
    item = copy / design / DOC
    item.parent.mkdir(parents=True, exist_ok=True)
    item.write_bytes(BODY)
    assert designs.verify(copy, plans) == 2 * len(BODY)
