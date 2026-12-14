"""Check interruption recovery, numerical source identification and score-free progress."""

import json
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks.wrapped_angular.calibration_checkpoint import check_engine, check_forecasts, inspect, progress
from benchmarks.wrapped_angular.calibration_design import MODES
from benchmarks.wrapped_angular.calibration_runs import STUDY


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
