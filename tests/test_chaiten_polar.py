import numpy as np
import pytest

from benchmarks.andes_chaiten_polar import locations, rounding_ranges, transform


def test_scale_and_offset_ignore_a_corrupt_station():
    q = np.array([3.0, 4j, 1 + 3j, 9 + 4j, 1 - 5j, 2 + 1j, 4 + 3j])
    p = (7 + 3j) + (3 - 2j) * q
    p[1] -= 900.0j
    t, s = transform(p, q)
    assert s == pytest.approx(3 - 2j) and t == pytest.approx(7 + 3j)
    with pytest.raises(ValueError, match="distinct"):
        transform(p, q * 0.0)


def test_pair_bounds_enclose_known_scale_after_rounding():
    rng = np.random.default_rng(1815)
    length = rng.uniform(5, 31, 150)
    az = rng.uniform(0, 360, 150)
    s = 1.135
    raw = 1000 * length * np.exp(1j * np.deg2rad(90 - az))
    p = np.round(690000 + 5200000j + s * raw * np.exp(1j * 0.83))
    _, q = locations(
        [
            dict(easting=0, northing=0, azimuth_deg=round(theta, 1), distance_km=round(r, 1))
            for theta, r in zip(az, length, strict=True)
        ]
    )
    i, j, lo, hi = rounding_ranges(p, q)
    assert len(i) == len(j) == 11175
    assert (lo <= s).all() and (hi >= s).all()
    assert (lo > 1.0).sum() > 11000
