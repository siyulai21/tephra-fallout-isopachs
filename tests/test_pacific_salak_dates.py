"""Independent checks of calendar resolution and conditional age controls."""
from csv import DictReader
from io import StringIO
import math
from statistics import NormalDist

import numpy as np
import pytest

from benchmarks import pacific_salak_dates as dates


def test_published_calibration_checks_and_support():
    files = dates.verify()
    rows = list(DictReader(StringIO(files["calibrations.csv"].decode())))
    assert len(rows) == 64
    lookup = {(r["curve"],int(r["printed_sd_divisor"]),r["lab"]):r for r in rows}
    assert len(lookup) == 64
    for lab in [r["lab"] for r in dates.source()]:
        one,two = (lookup["intcal13",k,lab] for k in (1,2))
        size = lambda rec: sum(abs(int(rec[v+"_delta"])) for v in ("young","old"))
        assert size(one) < size(two)
        assert .95 <= sum(map(float,one["reported_mass"].split())) < .97
    assert lookup["intcal13",1,"WK-1202"]["hpd_young_to_old"]=="17241–17942"
    assert lookup["shcal20",1,"WK-1202"]["hpd_young_to_old"]=="17131–17247 17253–17993"
    for r in rows:
        for v,k in (("young",0),("old",-1)):
            outer = int(r["hpd_young_to_old"].split()[k].split("–")[k])
            refined = float(r["refined_"+v])
            assert refined*4 == round(refined*4)
            assert abs(refined-outer)<=.75


def test_coincident_soil_dates_are_not_two_outcrops():
    rows = {r["sample"]:r for r in dates.source() if r["sample"]}
    a,b = rows["SK11-108"],rows["SK11-107"]
    assert [(r["latitude_s"],r["longitude_e"]) for r in (a,b)] == [("6.74656","106.76421")]*2
    assert a["spans"][0][1]<b["spans"][-1][0]
    assert not rows["SK11-89"]["latitude_s"]


def test_straight_curve_convolution():
    t = np.array([0.,50000.])
    grid = dates.clock((t,t-200.,np.array([40.,40.])),4)
    p = dates.density(grid,9800.,30.)
    assert p.sum()==pytest.approx(1.)
    assert grid[0] @ p==pytest.approx(10000.)
    assert ((grid[0]-10000.)**2) @ p == pytest.approx(50.**2)
    expected = NormalDist().inv_cdf((1.+dates.COVERAGE)/2.)*math.hypot(30.,40.)
    ((left,right,prob),) = dates.hpd(grid[0],p)
    assert left == pytest.approx(10000.-expected,abs=.25)
    assert right == 20000.-left
    assert prob>=dates.COVERAGE


def test_equal_peaks_keep_both_intervals_and_ties():
    t = np.arange(5)
    p = np.array([.03,.43,.08,.43,.03])
    assert dates.hpd(t,p,.40) == [(1.,1.,.43),(3.,3.,.43)]
    assert dates.within(t,p,[(0,1),(3,4)]) == pytest.approx([.46,.46])
    with pytest.raises(ValueError, match="boundary"):
        dates.density((t,t,np.ones_like(t)),0.,1.)


def test_curve_digest_required(tmp_path):
    p = tmp_path/"intcal13.14c"
    p.write_bytes(b"50000,47000,100\n0,0,100\n")
    with pytest.raises(ValueError, match="Curve edition"):
        dates.inputs(p,"intcal13")
