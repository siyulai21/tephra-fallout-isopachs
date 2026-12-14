"""Manufactured checks for the two-shape observation experiments."""

from math import erf, log

import numpy as np
import pytest

from benchmarks.wrapped_angular import volume_detection as v
from benchmarks.wrapped_angular import volume_detection_direct as d


def outcome(m, n, h=0, limit=0):
    return v.station(v.position(m, n, limit), h)


def test_degenerate_and_symmetry():
    assert outcome(0.5, 0.5) == (0, 0, 0)
    z = v.position(0.0, v.SCATTER, 0.0)
    assert z.low == z.high == 0.5
    b, r, e = v.station(z)
    assert 0 < b < r < e == 0.5
    # Reflection preserves indicators and exchanges the losses above and below.
    other = outcome(0.0, -v.SCATTER)
    assert other.binary == pytest.approx(b)
    assert r - b == pytest.approx(e - other.reported)
    m = 0.32
    a, c = outcome(m, -m), outcome(-m, m)
    assert a.binary == pytest.approx(c.binary)
    assert a.exact == pytest.approx(c.exact)
    assert outcome(m + 0.9, -m + 0.9, limit=0.9) == pytest.approx(a)


@pytest.mark.parametrize("k", range(3))
def test_common_scale_and_opposed_shifts(k):
    same = [v.position(m, m - 1.2, 0.0) for m in (-0.6, 0.1, 0.2)]
    h, err = v.minimize(same, k)
    assert h == pytest.approx(3.0)
    assert abs(v.values(same, h)[k]) < 1e-14
    conflict = [v.position(0, -0.4, 0.0), v.position(0, 0.4, 0.0)]
    h2, err = v.minimize(conflict, k)
    if k == 1:
        # Only the high readings are exact. Reflection swaps the two
        # conditional experiments. At zero the pair has positive derivative.
        p = 0.5 * (1 + erf(1 / 2**0.5))
        gradient = v.density(1) / (2 * p * (1 - p)) - 2 * v.density(0)
        assert gradient > 0 and -1 < h2 < 0
        assert sum(v.slope(x, 0.0, k) for x in conflict) == pytest.approx(gradient)
    else:
        assert h2 == pytest.approx(0, abs=1e-12)
    assert v.values(conflict, h2)[k] > 0
    combined = same + conflict
    u, _ = v.minimize(combined, k)
    assert 0 < u < 3 and v.minimize(combined * 2, k)[0] == pytest.approx(u)
    assert v.values(combined * 2, u) == pytest.approx([2 * x for x in v.values(combined, u)])
    step = 1.0e-5
    slope = (v.values(combined, u + step)[k] - v.values(combined, u - step)[k]) / (2 * step)
    assert abs(slope) < 1e-8


def test_both_branches_and_tails():
    m = np.array([-2.7, log(0.2), -0.2, 7.12])
    n = m + np.array([-0.1, -0.4, 0.2, 0.1])
    for h in [0.0, 0.5]:
        ref = d.conditional(m, n, h, *d.roots_legendre(192))
        actual = [v.terms(v.station(v.position(a, b), h)) for a, b in zip(m, n, strict=True)]
        components = np.array([[r[k] for k in ("binary", "depth", "below")] for r in actual])
        np.testing.assert_allclose(ref, components, rtol=0, atol=1e-10)
