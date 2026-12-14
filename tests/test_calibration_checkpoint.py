"""Check interruption recovery, numerical source identification and score-free progress."""

import json
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks.wrapped_angular.calibration_checkpoint import check_engine, check_forecasts, inspect, progress
from benchmarks.wrapped_angular.calibration_design import ARMS, MODES, cases
from benchmarks.wrapped_angular.calibration_runs import STUDY
from benchmarks.wrapped_angular.calibration_summary import tables
from benchmarks.wrapped_angular.calibration_trial import assignments


def test_exact_worker_subsets_retain_all_frozen_inputs_in_original_order():
    rows = list(cases())
    expected = [(name, data) for arm in ARMS for name, _, _, treatment, data in rows if arm == treatment]
    jobs = assignments(rows)
    assert len(jobs) == 84 and len({name for name, _ in jobs}) == 84
    assert all(a == b and x is y for (a, x), (b, y) in zip(jobs, expected, strict=True))
    names = [name for name, _ in jobs]
    assert [name for name, _ in assignments(rows, surveys=names[::3][::-1])] == names[::3]
    assert [name for name, _ in assignments(rows, arms=["truncated"], surveys=[names[-1]])] == [names[-1]]
    with pytest.raises(ValueError, match="outside"):
        assignments(rows, arms=["truncated"], surveys=[names[0]])
    with pytest.raises(ValueError, match="outside"):
        assignments(rows, surveys=["new-field"])
    with pytest.raises(ValueError, match="distinct"):
        assignments(rows, surveys=[names[0], names[0]])


def test_candidate_code_signature_and_runtime():
    engines = []
    for mode in MODES[1:]:
        with ZipFile(STUDY / "historical" / f"{mode}.zip") as archive:
            engine = archive.read("engine.json")
        engines.append(check_engine(engine, mode))
        wrong = json.loads(engine)
        wrong["numerical_checks_sha256"] = "invalid"
        with pytest.raises(ValueError, match="numerical code"):
            check_engine(json.dumps(wrong), mode)
        with pytest.raises(ValueError, match="Mislabeled"):
            check_engine(engine, MODES[0])
    assert engines[0] == engines[1]


def test_earlier_baseline_cannot_enter_prospective_comparison():
    with ZipFile(STUDY / "historical" / f"{MODES[0]}.zip") as archive:
        base = archive.read("engine.json")
    check_engine(base, MODES[0], historical=True)
    with pytest.raises(ValueError, match="numerical code"):
        check_engine(base, MODES[0])


def test_incomplete_inputs_cannot_publish_or_score(tmp_path):
    release = tmp_path / "release"
    with pytest.raises(ValueError, match="incomplete prospective"):
        tables(release, source=tmp_path)
    assert not release.exists()


def test_incomplete_array_and_wrong_signature(tmp_path):
    assert sum(c["pending"] for c in progress(tmp_path).values()) == 252
    args = (tmp_path, MODES[0], "field", None, None, None)
    assert inspect(*args) == "pending"
    (tmp_path / "field.npz").write_bytes(b"unfinished")
    assert inspect(*args) == "partial"
    (tmp_path / "field.json").write_text(json.dumps(dict(archive_sha256="invalid")))
    with pytest.raises(ValueError, match="Damaged arrays"):
        inspect(*args)
    with pytest.raises(ValueError, match="Invalid thickness"):
        check_forecasts(np.array([[1.], [.5], [2.]]))
