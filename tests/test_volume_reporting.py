"""Numerical and interruption controls for the open reporting study."""

from math import log

import numpy as np
import pytest
from scipy.stats import binom

from benchmarks.wrapped_angular import volume_reporting as r
from benchmarks.wrapped_angular import volume_reporting_proof as stats
from benchmarks.wrapped_angular import volume_reporting_study as study


def test_strict_limits_and_which_tail():
    lo, hi = r.REPORTS["both"]
    y = np.array([[lo - 1.0, lo, hi, hi + 1.0]])
    below, exact, above = r.indicators(y, (lo, hi))
    assert below.tolist() == [[True, False, False, False]]
    assert above.tolist() == [[False, False, False, True]]
    assert exact.tolist() == [[False, True, True, False]]
    for value, field, direction in ((lo - 2, lo, -1), (hi + 2, hi, 1)):
        z = np.array([[value]])
        ll = r.likelihood(z, np.array([field]), (lo, hi), r.indicators(z, (lo, hi)))[0]
        assert ll[120] == pytest.approx(log(0.5))
        assert np.all(direction * np.diff(ll) > 0)
    with pytest.raises(ValueError):
        r.indicators(y, (hi, lo))


def test_lattice_aliasing_and_truncation():
    v = (96 / 0.4**2 + 1 / 16) ** -1
    centre = 0.011
    test = -0.5 * (r.GRID - centre) ** 2 / v - 0.5 * log(2 * np.pi * v)
    for stride in (1, 2):
        integral, logtail = r.lattice(test[None, :], stride)
        assert abs(np.expm1(integral[0])) <= r.lattice_bound(96, stride * 0.02) + 2e-14
        assert logtail < -1000
    with pytest.raises(ValueError, match="decrease"):
        r.lattice(r.GRID[None, :])
    with pytest.raises(ValueError, match="large"):
        r.lattice(-(r.GRID[None, :] ** 2))


def test_forward_reverse_and_mixed_reports():
    base = np.linspace(-3, 6, 96)
    f = np.stack([base + 0.12 * np.cos(base), base + 0.10 * np.sin(3 * base)])
    y = np.stack([base, base + 0.33, base - 0.4])
    fixed = r.choices()
    for name in r.REPORTS:
        a, counts, controls = r.scores(y, f, name, fixed, crosscheck=name == "both")
        b, other, _ = r.scores(y, f[::-1], name, {k: rule.reverse() for k, rule in fixed.items()})
        assert counts == other
        if name == "both":
            assert min(counts.values()) > 0 and controls["direct"] < 1e-7
        for model in r.MODELS:
            np.testing.assert_allclose(a[model], -b[model], atol=1e-10)


def test_pairing_ties_and_uncertainty():
    small = r.ERROR / 2
    z = np.array([0.0, -small, small, -2.0, 3.0])
    a = r.outcomes(z, 1)
    b = r.outcomes(-z, 1)
    only = stats.switches(a, b)
    np.testing.assert_array_equal(
        only,
        [
            [False, True, False, True, False],
            [False, False, False, True, False],
            [True, True, True, True, False],
        ],
    )
    for t in (0, 1):
        source = {key: np.resize(z, r.BATCH) for key in r.KEYS}
        packet = stats.collapse(source, t)
        raw = study.pack(packet)
        assert study.unpack(raw) == packet
        restored = stats.restore(packet, t)
        assert np.all(restored[0, :, 0] == bool(t)) and restored[3, :, 0].all()
        np.testing.assert_array_equal(restored[:3, -1], r.outcomes(source[r.KEYS[-1]], t))
        with pytest.raises(ValueError):
            stats.restore(packet, 1 - t)
        with pytest.raises(ValueError):
            stats.restore(dict(packet, unresolved=[]), t)
        with pytest.raises(ValueError, match="integrity"):
            study.unpack(raw.replace(b'"ties"', b'"lost"'))


def test_precision_and_family():
    for left, right in ((0, 0), (4, 7), (16, 16), (31, 31)):
        l, h = stats.interval(left, right, 31)
        if left:
            assert binom.sf(left - 1, 31, l) == pytest.approx(stats.ALPHA / 2, abs=1e-13)
        if right < 31:
            assert binom.cdf(right, 31, h) == pytest.approx(stats.ALPHA / 2, abs=1e-13)
    for pair in ((2, 1), (0, 32), (-1, 0)):
        with pytest.raises(ValueError):
            stats.interval(*pair, 31)
    impossible = np.zeros((3, r.N), dtype=bool)
    impossible[0, 4] = True
    with pytest.raises(ValueError, match="Impossible"):
        stats.summarize(impossible)
    assert len(set(stats.EDGES)) == 33
    assert (len(r.KEYS) + 2 * len(stats.EDGES)) * 2 * len(r.SEEDS) == stats.FAMILY == 504
    assert len(study.BLOCKS) == 192


def test_inputs_and_noiseless_calibration():
    assert len(study.design()["fields"]) == 3
    assert study.check_profiles() <= r.ERROR
    assert len(study.old_risks()) == 36


def test_no_overwrite_and_incomplete(tmp_path):
    path = tmp_path / "one.json"
    study.put_once(path, b"abc")
    study.put_once(path, b"abc")
    with pytest.raises(ValueError):
        study.put_once(path, b"replacement")
    assert path.read_bytes() == b"abc"
    with pytest.raises(ValueError, match="every ordered"):
        study.products([], {})
