"""Concurrent scratch folders must never overwrite or combine incompatible survey results."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from benchmarks.wrapped_angular.calibration_design import MODES
from benchmarks.wrapped_angular.calibration_join import install, inventory, join
from benchmarks.wrapped_angular.calibration_runs import STUDY, digest


def engine(folder: Path, mode=MODES[1]):
    target = folder / mode / "engine.json"
    target.parent.mkdir(parents=True)
    with ZipFile(STUDY / "historical" / f"{mode}.zip") as archive:
        target.write_bytes(archive.read(target.name))
    return target


def test_publication_is_independent_and_cannot_overwrite(tmp_path):
    source, dest = (tmp_path / key for key in ("worker", "joined"))
    source.write_bytes(b"receipt")
    fingerprint = digest(source)
    install(source, dest, fingerprint)
    install(source, dest, fingerprint)
    source.write_bytes(b"replaced")
    assert dest.read_bytes() == b"receipt"
    with pytest.raises(ValueError, match="Conflicting"):
        install(source, dest, digest(source))
    with pytest.raises(ValueError, match="changed during merge"):
        install(source, tmp_path / "different", fingerprint)
    assert dest.read_bytes() == b"receipt" and not (tmp_path / "different").exists()


def test_incomplete_arrays_and_duplicate_identity(tmp_path):
    first, second, dest = (tmp_path / key for key in ("one", "two", "joined"))
    engine(first)
    raw = engine(second)
    orphan = raw.parent / "fork-72437-inspected.npz"
    orphan.write_bytes(b"unfinished")
    counts = join([first, second], dest)
    assert sum(group["pending"] for group in counts.values()) == 252
    assert not (dest / MODES[1] / orphan.name).exists()
    with pytest.raises(ValueError, match="separate"):
        join([first], first / "joined")
    raw.write_bytes(raw.read_bytes()+b"\n")
    with pytest.raises(ValueError, match="Different results"):
        inventory([first, second])
    runtime = json.loads(raw.read_text())
    runtime["python"] = "different"
    raw.write_text(json.dumps(runtime))
    with pytest.raises(ValueError, match="Mixed"):
        inventory([first, second])
