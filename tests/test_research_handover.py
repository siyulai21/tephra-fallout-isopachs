"""A separately authorized handover can be checked without exposing local results."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import research_handover as handover

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX snapshot checks")


def digest(body):
    return sha256(body).hexdigest()


def line(name, value=b"private sentinel"):
    return digest(value).encode() + b"  " + name + b"\n"


def run(manifest, body, *more, expect=0):
    call = subprocess.run(
        [
            sys.executable,
            "-ISB",
            handover.__file__,
            manifest,
            "--sha256",
            digest(body),
            "--count",
            str(body.count(b"\n")),
            *more,
        ],
        cwd=manifest.parent,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert call.returncode == expect, call
    output = call.stderr + call.stdout
    for private in ("private sentinel", "private-subject", str(manifest)):
        assert private not in output
    return output


def test_separate_identity_before_files_and_explicit_opt_in(tmp_path):
    sheet = tmp_path / "PRIVATE.sha256"
    body = line(b"README.md", b"plan") + line("private-subject/étude A.md".encode())
    sheet.write_bytes(body)
    assert "remain unchecked" in run(sheet, body)
    note = tmp_path / "README.md"
    note.write_bytes(b"plan")
    assert "row 2" in run(sheet, body, "--files", expect=2)
    item = tmp_path / "private-subject" / "étude A.md"
    item.parent.mkdir()
    item.write_bytes(b"private sentinel")
    # An unlisted, unrelated directory never becomes a requirement.
    (tmp_path / "other").mkdir()
    assert "Every listed file matched" in run(sheet, body, "--files")
    item.write_text("changed")
    assert "remain unchecked" in run(sheet, body)
    assert "digest differs at row 2" in run(sheet, body, "--files", expect=2)
    # An older, independently valid digest says nothing about the superseding edition.
    sheet.write_bytes(line(b"README.md", b"plan"))
    assert "Manifest digest differs" in run(sheet, body, "--files", expect=2)
    assert "Every listed file matched" in run(sheet, sheet.read_bytes(), "--files")


@pytest.mark.parametrize(
    "path",
    [
        b"",
        b"/absolute",
        b"../escape",
        b"sub/..",
        b"./file",
        b"two//parts",
        b"sub/.git/HEAD",
        b"file/",
        b"a:b",
        b" a",
        b"a ",
        b"a/ b",
        b"a\\b",
        b"a\t",
        b"a\x7f",
        b"a\x00",
        b"a\xff",
    ],
)
def test_reject_ambiguous_rows_even_with_matching_digest(path):
    body = line(path)
    with pytest.raises(ValueError, match="row 1"):
        handover.inventory(body, digest(body), 1)


@pytest.mark.parametrize(
    "body,count",
    [
        (line(b"a") + line(b"a"), 2),
        (line(b"A") + line(b"a"), 2),
        (line(b"a").replace(b"  ", b" *"), 1),
        (line(b"a").upper(), 1),
        (line(b"a")[:-1], 1),
        (line(b"a") + b"\n", 2),
        (line(b"a"), 2),
        (line(b"a\r"), 1),
        (b"f" * (handover.LIMIT + 1), 1),
    ],
)
def test_structure_and_count(body, count):
    with pytest.raises(ValueError):
        handover.inventory(body, digest(body), count)


def test_reject_missing_anchor_before_opening():
    for checksum, count in [("g" * 64, 1), (digest(b""), 0), ("", 1)]:
        with pytest.raises(ValueError, match="lowercase"):
            handover.check(Path("missing"), checksum, count, files=True)


def test_whole_manifest_validated_first(tmp_path):
    sheet = tmp_path / "inventory"
    body = line(b"missing") + line(b"../blocked")
    sheet.write_bytes(body)
    assert "row 2" in run(sheet, body, "--files", expect=2)
    assert "Manifest digest differs" in run(sheet, line(b"missing"), "--files", expect=2)
    with pytest.raises(ValueError, match="file count"):
        handover.check(sheet, digest(body), 1, files=True)


@pytest.mark.parametrize("target", ["direct", "nested/file", "pipe", "directory"])
def test_reject_links_and_special_files_without_blocking(tmp_path, target):
    folder = tmp_path / "trusted"
    folder.mkdir()
    sheet = folder / "inventory"
    body = line(target.encode())
    sheet.write_bytes(body)
    (tmp_path / "file").write_bytes(b"private sentinel")
    (folder / "direct").symlink_to(tmp_path / "file")
    (folder / "nested").symlink_to(tmp_path, target_is_directory=True)
    os.mkfifo(folder / "pipe")
    (folder / "directory").mkdir()
    assert "remain unchecked" in run(sheet, body)
    assert "row 1" in run(sheet, body, "--files", expect=2)


def test_manifest_itself_must_be_regular(tmp_path):
    body = line(b"x")
    sheet = tmp_path / "inventory"
    sheet.write_bytes(body)
    (tmp_path / "link").symlink_to(sheet)
    os.mkfifo(tmp_path / "pipe")
    for name in ["link", "pipe", "absent"]:
        assert "regular manifest" in run(tmp_path / name, body, expect=2)
