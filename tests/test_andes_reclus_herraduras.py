"""Sensitivity of the DH assays. No inferred age of fallout."""
from math import erf, exp, pi, sqrt

import numpy as np
import pytest

from benchmarks import andes_reclus_herraduras as dh


def test_individual_dates_and_directionless_replay():
    (a, b), record = dh.inputs()
    assert (a.age, a.sd) == (12825, 110)
    assert (b.age, b.sd) == (11380, 150)
    assert a.direction == b.direction == ""
    assert record["id"] == "SHCal20"
    assert len(dh.run()) == 3
    rows = dh.dc.read_csv(dh.OUT/"calibrations.csv")
    assert [s["key"] for s in rows] == [a.key, b.key]
    assert float(rows[0]["q025"]) > float(rows[1]["q975"])
    assert len(rows[1]["hpd954"].split("|")) == 3


def test_correlation_limits_and_scale():
    a, b = dh.inputs()[0]
    lo, indep, hi = dh.run()
    assert lo["difference_yr"] == 1445
    assert (lo["sd_yr"], hi["sd_yr"]) == (260, 40)
    assert lo["offset_to_two_sd_yr"] == 925
    assert indep["z"] == pytest.approx(1445/sqrt(110**2+150**2))
    assert float(lo["gaussian_two_sided"]) == pytest.approx(1-erf(1445/(260*sqrt(2))), rel=1e-7)
    assert 0 < float(hi["gaussian_two_sided"]) < 1e-280
    assert float(lo["variance_only_upper"]) == pytest.approx((260/1445)**2)
    for rho in np.linspace(-1, 1, 25):
        row = dh.difference(b, a, rho)
        assert lo["z"] <= row["z"] <= hi["z"]
        assert float(row["gaussian_two_sided"]) <= float(row["variance_only_upper"])
    for rho in (-1.01, 1.01, np.nan):
        with pytest.raises(ValueError):
            dh.difference(a, b, rho)


def test_normalizer_against_flat_curve():
    sample = dh.ages.Sample("unit", 20, 4, "", "bone")
    t = np.array([0, 8, 13, 19, dh.ages.LIMIT+2000], dtype=float)
    c = dh.ages.Curve(t, np.full_like(t, 23), np.full_like(t, 3))
    expected = dh.ages.LIMIT*exp(-.5*(3/5)**2)/(sqrt(2*pi)*5)
    assert dh.normalizer(c, sample, 12) == pytest.approx(expected, rel=1e-13)
    assert dh.normalizer(c, sample, 24) == pytest.approx(expected, rel=1e-13)
