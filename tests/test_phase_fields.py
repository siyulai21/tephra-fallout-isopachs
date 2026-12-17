"""Structural and numerical controls for the synthetic phase-sum comparison."""

from itertools import product

import numpy as np
import pytest

from benchmarks import phase_fields as phase


def test_paired_identifies_sum_but_not_components():
    _, design, y, _ = phase.system("paired", "phases", 0)
    amplitudes = phase.TRUTH.ravel()
    shift = np.array([1., -np.exp(-.8), -1., np.exp(-.8)])
    assert np.all(amplitudes + shift > 0)
    assert np.allclose(design @ (amplitudes + shift), y, atol=1e-12, rtol=0)
    add = np.tile(np.eye(2), (1, 2))
    assert np.allclose(add @ shift, 0)
    for name, rank, together in (("separated", 3, 4), ("paired", 3, 3),
                                  ("bridge", 4, 4), ("distal", 4, 4)):
        w, m, _, _ = phase.system(name, "phases", 0)
        assert np.linalg.matrix_rank(m) == rank
        assert np.linalg.matrix_rank(np.vstack((m, add))) == together
        assert np.linalg.matrix_rank(np.vstack((m, w))) == together


def test_extremes_and_extra_reading():
    args = phase.system("separated", "phases", 0)
    low, high = phase.limits(*args)
    for x in (low, high):
        assert np.allclose(args[1] @ x, args[2], rtol=0, atol=1e-10)
    assert args[0] @ low < phase.TARGET < args[0] @ high
    a15 = phase.profile(15)
    assert low[:2] @ a15 < phase.TRUTH[0] @ a15 < high[:2] @ a15
    assert np.allclose(phase.limits(*phase.system("bridge", "phases", 0)), phase.TRUTH.ravel())


def test_coincident_volume_width_and_reversed_extrema():
    # Distal totals fix the sum. Moving one coefficient by one representable
    # step exposed a roundoff reversal on one solver build.
    w, m, lo, hi = phase.system("distal", "bounds", 0)
    m[2, 1] = np.nextafter(m[2, 1], 0.)
    low, high = phase.limits(w, m, lo, hi)
    assert phase.width_percent(w @ low, w @ high) == "0.0000"
    v = phase.TARGET
    assert phase.width_percent(np.nextafter(v, np.inf), v) == "0.0000"
    assert phase.width_percent(v, v * 1.1) == "10.0000"
    for invalid in (v - 1e-10, np.nan, np.inf):
        with pytest.raises(ValueError, match="volume interval"):
            phase.width_percent(v, invalid)


def test_roster_and_failure_controls():
    data = {(r["design"], r["method"], r["tolerance_pct"]): r for r in phase.results()}
    expected = set(product(phase.DESIGNS, ["phases", "bounds", "as_total"], [0, 10]))
    expected |= set(product(["bridge"], ["mislabel", "hidden"], [0, 10]))
    assert set(data) == expected
    assert phase.table() == (phase.HERE / "ranges.csv").read_bytes()
    for (design, method, tol), row in data.items():
        if method in ("phases", "bounds") or design == "paired":
            assert row["covers"] == 1
        elif method == "as_total":
            assert row["status"] == "infeasible"
        elif method == "hidden":
            assert row["status"] == "unbounded" and row["high_km3"] == ""
    wrong = data["bridge", "mislabel", 0]
    assert (wrong["status"], wrong["covers"]) == ("unique", 0)
    assert float(wrong["low_km3"]) == pytest.approx(.554072414, abs=1e-9)
    with pytest.raises(ValueError):
        phase.system("bridge", "unknown", .1)
