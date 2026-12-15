"""A valid prefix must not silently remove an amendment from the next session."""

from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts import research_brief as brief, research_designs as designs
from scripts.research_history import recover


def test_live_agenda_requires_one_register_receipt():
    plans = brief.registered(brief.agenda(), require_receipt=True)
    assert plans
    tool = brief.ROOT / "scripts/research_brief.py"
    result = subprocess.check_output([sys.executable, "-IS", tool, "--check-register"], text=True)
    assert f"{len(plans)} designs" in result
    assert sha256((brief.ROOT / "docs/research/study-register.csv").read_bytes()).hexdigest() in result


@pytest.fixture
def example(tmp_path):
    root = tmp_path / "offline"
    work = root / "docs/research/work"
    work.mkdir(parents=True)
    scripts = root / "scripts"
    scripts.mkdir()
    for file in ("research_brief.py", "research_designs.py"):
        shutil.copyfile(brief.ROOT / "scripts" / file, scripts / file)
    store = tmp_path / "designs"
    csv = [",".join(brief.REGISTER)]
    for name, study, required in [("east", "Example", "a"), ("west", "Amendment", "b")]:
        data = (study + "\n").encode()
        rel = f"comparisons/example/{study}.md"
        rev = required * 40
        csv.append(f"{name},{study},{rev},{rel},{sha256(data).hexdigest()},Read the amendment.")
        p = store / rev / rel
        p.parent.mkdir(parents=True)
        p.write_bytes(data)
        (work / (name + ".md")).write_text(
            f"# Which protocol applies?\n\nReviewed 2026-12-01 UTC at `{rev}`.\n\n"
            "## Evidence\n\n[Local inputs](../../../unavailable/)\n\n"
            "## Next test\n\nVerify the two records.\n\n"
            "## Decision\n\nRequire both.\n\n## Recovery\n\nRead the protocol.\n",
            encoding="utf-8",
        )
    register = work.parent / "study-register.csv"
    register.write_bytes(("\n".join(csv) + "\n").encode())
    receipt = brief.register_line(register.read_bytes(), 2)
    (work.parent / "README.md").write_text(
        f"# Agenda\n\n{receipt}\n\n[East](work/east.md) [West](work/west.md)\n", encoding="utf-8"
    )
    change = brief.registered(brief.agenda(root, partial=True), root)[1]
    with (work / "east.md").open("a") as f:
        f.write(f"\n[Required correction]({change.location()}#control)\n")
    return root, register, store


def run(root, program, *args):
    return subprocess.run(
        [sys.executable, "-IS", root / "scripts" / (program + ".py"), *args],
        cwd=root.parent,
        text=True,
        capture_output=True,
    )


def test_complete_row_cut_cannot_hide_an_amendment(example, tmp_path):
    root, register, store = example
    cmd = ("research_designs", "--topic", "east", "--verify", store)
    assert "2 registered designs verified" in run(root, *cmd).stdout
    assert "2 designs" in run(root, "research_brief", "--check-register").stdout
    # The transfer lost the amendment in both the index and the folder.
    (store / ("b" * 40) / "comparisons/example/Amendment.md").rename(tmp_path / "separate")
    assert "Missing regular file" in run(root, *cmd).stderr
    register.write_bytes(b"".join(register.read_bytes().splitlines(keepends=True)[:-1]))
    for argv in [
        cmd,
        ("research_designs", "--topic", "east", "--save", tmp_path / "never"),
        ("research_brief", "--check-register"),
        ("research_brief", "--partial", "--find", "east"),
        ("research_brief", "--partial", "--topic", "east", "--plans"),
    ]:
        result = run(root, *argv)
        assert result.returncode == 2 and "differs from the agenda receipt" in result.stderr
        assert "registered designs verified" not in result.stdout
    assert not (tmp_path / "never").exists()
    assert "Verify the two records" in run(root, "research_brief", "--partial").stdout
    with pytest.raises(ValueError, match="agenda receipt"):
        designs.selected(root, "east")


@pytest.mark.parametrize("change", ["same_count", "count", "twice", "line_endings", "lost_newline", "empty"])
def test_corrupt_but_parseable_editions(example, change):
    root, register, _ = example
    page = register.with_name("README.md")
    body = register.read_bytes()
    index = page.read_text(encoding="utf-8")
    if change == "same_count":
        register.write_bytes(body.replace(b"Read the", b"Skip the"))
    if change == "count":
        page.write_text(index.replace("2 designs", "1 designs"), encoding="utf-8")
    if change == "twice":
        page.write_text(index + brief.register_line(body, 2) + "\n", encoding="utf-8")
    if change == "line_endings":
        register.write_bytes(body.replace(b"\n", b"\r\n"))
    if change == "lost_newline":
        register.write_bytes(body[:-1])
    if change == "empty":
        register.write_bytes(body.splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="agenda receipt"):
        designs.selected(root)


def test_older_edition_is_readable_but_cannot_pass_the_receipt_check(example):
    root, register, _ = example
    page = register.with_name("README.md")
    page.write_text("[East](work/east.md) [West](work/west.md)\n")
    default = run(root, "research_brief", "--partial", "--plans")
    assert default.returncode == 0 and "Coverage unverified" in default.stderr
    current = run(root, "research_brief", "--check-register")
    assert current.returncode == 2 and "Coverage unverified" in current.stderr


def test_register_hash_and_parsing_share_one_byte_stream(example, monkeypatch):
    root, register, _ = example
    trusted = register.read_bytes()
    old = Path.read_bytes
    reads = []

    def capture(path):
        if path == register:
            reads.append(path)
            return trusted if len(reads) == 1 else trusted.splitlines(keepends=True)[0]
        return old(path)

    monkeypatch.setattr(Path, "read_bytes", capture)
    assert len(designs.selected(root, "east")) == 2 and reads == [register]


def test_register_symlink_is_rejected(example):
    root, register, _ = example
    saved = register.rename(register.with_name("alternate"))
    try:
        register.symlink_to(saved)
    except OSError:
        pytest.skip("Needs symbolic links")
    with pytest.raises(ValueError, match="Symbolic link"):
        designs.selected(root)


def test_history_checks_the_complete_list_before_filtering(example):
    root, register, _ = example
    subprocess.run(["git", "init", "-q", "--object-format=sha1", "--template="], cwd=root, check=True)
    register.write_bytes(register.read_bytes().splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="agenda receipt"):
        recover(root, b"0" * 40 + b"\trefs/heads/main\n", "east")
