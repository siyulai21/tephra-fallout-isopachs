"""Sealed trial CLI safeguards. Inputs are entirely manufactured or empty."""

import argparse
from collections import Counter
from json import dumps, loads
import sys
from zipfile import ZipFile

import pytest

from benchmarks.wrapped_angular import calibration_checkpoint as checks
from benchmarks.wrapped_angular.calibration_design import ARMS, MODES
from benchmarks.wrapped_angular.calibration_private_cli import private_call
from benchmarks.wrapped_angular.calibration_runs import STUDY


def command(monkeypatch, root, *options):
    monkeypatch.setattr(sys, "argv", ["reader", "--run", str(root), *options])
    checks.main()


def test_missing_workspace_fails_without_creation_or_next(tmp_path, monkeypatch, capsys):
    missing = tmp_path/"nothing-here"
    with pytest.raises(SystemExit) as exc:
        command(monkeypatch, missing, "--next", "--complete")
    captured = capsys.readouterr()
    assert exc.value.code == 2 and not missing.exists()
    assert not captured.out and "Missing study folder" in captured.err
    assert "--surveys" not in captured.err


def test_empty_workspace_then_in_flight_array_never_dispatches(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        command(monkeypatch, tmp_path, "--next", "--complete")
    text = capsys.readouterr().out
    assert "0/252" in text and "--surveys single-72437-inspected --modes local-direction" in text
    assert not list(tmp_path.iterdir())
    mode = MODES[0]
    folder = tmp_path/mode
    folder.mkdir()
    # Public historical baseline has a different engine. Use the public candidate metadata.
    with ZipFile(STUDY/"historical"/(MODES[1]+".zip")) as source:
        meta = loads(source.read("engine.json"))
    (folder/"engine.json").write_text(dumps(dict(meta, transport=mode)))
    partial = folder/"single-72437-inspected.npz"
    partial.write_bytes(b"in flight and not readable as a numerical archive")
    with pytest.raises(SystemExit):
        command(monkeypatch, tmp_path, "--next", "--complete")
    text = capsys.readouterr().out
    assert "0/252" in text and "--surveys single-72437-inspected --modes normalized-transport" in text
    assert "--modes local-direction" not in text and not partial.with_suffix(".json").exists()
    assert partial.read_bytes().startswith(b"in flight")


def test_all_claimed_and_race(tmp_path):
    claimed = {(m, a): Counter(passed=11, warning=1) for m in MODES for a in ARMS}
    for m in MODES:
        base = tmp_path/m
        base.mkdir()
        for a in ARMS:
            for seed in checks.SEEDS:
                for shape in checks.FIELDS:
                    (base/f"{shape}-{seed}-{a}.json").touch()
    assert checks.pending_choice(tmp_path, claimed) is None
    next(base.glob("*.json")).unlink()
    with pytest.raises(ValueError, match="changed"):
        checks.pending_choice(tmp_path, claimed)


@pytest.mark.parametrize("error", [AssertionError, SystemExit, KeyboardInterrupt, OSError])
def test_cli_guard_rejects_leaking_diagnostics(capsys, error):
    def malformed():
        print("PRIVATE")
        print("PRIVATE", file=sys.stderr)
        raise error("PRIVATE")

    with pytest.raises(SystemExit) as exc:
        private_call(argparse.ArgumentParser(prog="verify"), malformed)
    captured = capsys.readouterr()
    assert exc.value.code == 2 and not captured.out
    assert "PRIVATE" not in captured.err and "Private checkpoint" in captured.err
