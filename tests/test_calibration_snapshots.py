"""A transitive source change must invalidate the additional archive check."""

import hashlib

import pytest

from benchmarks.wrapped_angular.calibration_snapshots import CANDIDATE, EXPECTED, check, signature


def test_source_manifest_checks_transitive_dependencies_and_order(tmp_path, monkeypatch):
    directory = tmp_path / "src/empirical_isopach/core"
    directory.mkdir(parents=True)
    files = {"src/empirical_isopach/core/conditioning.py": b"nested\n", "src/Laea.py": b"flat\n"}
    for path, contents in files.items():
        (tmp_path / path).write_bytes(contents)
    text = "".join(f"{hashlib.sha256(files[path]).hexdigest()}  {path}\n" for path in sorted(files))
    expected = hashlib.sha256(text.encode()).hexdigest()
    monkeypatch.setitem(EXPECTED, CANDIDATE, expected)
    (directory / "ignored.pyc").write_bytes(b"cache")
    assert check(tmp_path, CANDIDATE) == (2, expected)
    (directory / "conditioning.py").write_bytes(b"changed\n")
    with pytest.raises(ValueError, match="Different source snapshot"):
        check(tmp_path, CANDIDATE)
    (directory / "conditioning.py").write_bytes(b"nested\n")
    (directory / "extra.py").write_bytes(b"more")
    assert signature(tmp_path)[0] == 3
    with pytest.raises(ValueError, match="Different source snapshot"):
        check(tmp_path, CANDIDATE)
