"""Challenge the covariance check with duplicate and incompatible design choices."""

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.wrapped_angular import enco_huilo_covariance as check
from benchmarks.wrapped_angular.calibration_occupancy_match import DESIGNS


def packet():
    rows = np.arange(8192)
    group = SimpleNamespace(index=rows, shape=rows % 3, design=DESIGNS[0], covariance=np.eye(2))
    return SimpleNamespace(weights=np.full(8192, 1 / 8192), groups=[group])


def test_use_full_variant_range_and_hash_ordered_labels(monkeypatch):
    values = np.zeros((check.VARIANTS, 4))
    values[7] = np.eye(2).ravel()
    monkeypatch.setattr(check, "candidates", lambda *a: [(values,)])
    field = packet()
    row = check.identify(None, field, {})
    a = np.empty((8192, 2), dtype="<i8")
    a[:, 0] = 7
    a[:, 1] = np.arange(8192) % 3
    assert row == dict(slots=8192, distinct=3, max_best=0.0, assignment_hash=sha256(a.tobytes()).hexdigest())
    field.groups[0].shape[:2] = [1, 0]
    assert check.identify(None, field, {})["assignment_hash"] != row["assignment_hash"]


def test_any_ambiguity_or_missing_label_fails(monkeypatch):
    values = np.zeros((check.VARIANTS, 4))
    values[0] = np.eye(2).ravel()
    values[-1] = values[0]
    monkeypatch.setattr(check, "candidates", lambda *a: [(values,)])
    with pytest.raises(ValueError, match="unique"):
        check.identify(None, packet(), {})
    values[:] = 0.0
    with pytest.raises(ValueError, match="compatible"):
        check.identify(None, packet(), {})
    values[3] = np.eye(2).ravel()
    field = packet()
    field.weights[:2] = [0.0, 2 / 8192]
    with pytest.raises(ValueError, match="positive"):
        check.identify(None, field, {})
