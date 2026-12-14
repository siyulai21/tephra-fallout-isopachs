import numpy as np
import pytest

from benchmarks.andes_chaiten_polar import (
    AUDIT,
    SOURCE,
    diagnostic,
    locations,
    read,
    rounding_ranges,
    run,
    transform,
)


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


def test_chaiten_replay_and_incompatibility_without_screened_positions():
    run(verify=True)
    maps = {
        r["link"]: complex(float(r["east_m"]), float(r["north_m"]))
        for r in read(AUDIT / "figure-sites.csv")
        if r["id"].startswith("A1-")
    }
    rows, d = diagnostic(read(SOURCE), maps)
    assert set(d["flagged"]) == {"RA09", "RA08", "RM02", "F11"}
    assert all(float(r["map_to_utm_m"]) < 85.0 for r in rows if r["flag_150m"])
    bounds = d["rounding_only"]["excluding_flagged"]
    assert bounds["max_lower"] > bounds["min_upper"]
    assert d["fits"]["north"]["other_table_median_m"] < 50.0
    assert d["fits"]["southeast"]["other_table_median_m"] < 130.0
    assert 1.14 < min(x["scale"] for x in d["fits"].values())
    assert 1.16 > max(x["scale"] for x in d["fits"].values())
    assert len(rows) == 69
