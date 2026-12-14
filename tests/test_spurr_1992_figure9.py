"""Checks for an independent reconstruction of the two printed June lines."""
import csv
import math

import numpy as np
import pytest
from scipy.integrate import quad

from benchmarks import spurr_1992_figure9 as figure


def ledger(name):
    with (figure.FOLDER / name).open() as handle:
        return list(csv.DictReader(handle))


def test_offline_figure9_replay_and_signed_source():
    for name, data in figure.build().items():
        assert (figure.FOLDER / name).read_bytes() == data
    raw = (figure.FOLDER / "drawings.csv").read_bytes()
    with pytest.raises(ValueError, match="Incomplete"):
        figure.read_boxes(b"\n".join(raw.splitlines()[:-1]))


def test_intersection_and_quadrature_in_area():
    """Independently regress positive tick values and integrate over raw area."""
    marks = ledger("drawings.csv")
    b = {int(row["drawing"]): [float(row[key]) for key in ("left", "top", "right", "bottom")]
         for row in marks if row["panel"] == "B"}
    x_ticks = [b[33][0]] + [(b[i][0]+b[i][2])/2 for i in (48, 46, 44, 42, 40, 38, 36, 34)]
    y_ticks = [(b[i][1]+b[i][3])/2 for i in (50, 51, 52, 53)]
    xp = np.polyfit(x_ticks, np.arange(0, 41, 5), 1)
    yp = np.polyfit(y_ticks, np.log([1, 10, 100, 1000]), 1)
    slopes = []
    for i in (69, 70):
        x0, y0, x1, y1 = b[i]
        x = np.polyval(xp, [x0, x1])
        y = np.polyval(yp, [y0, y1])
        slopes.append(np.polyfit(x, y, 1))
    (m, y), (n, z) = slopes
    boundary = ((z-y)/(m-n))**2
    near = quad(lambda a: math.exp(y+m*math.sqrt(a)), 0, boundary, epsabs=1e-9)[0]
    far = quad(lambda a: math.exp(z+n*math.sqrt(a)), boundary, math.inf, epsabs=1e-9)[0]
    [row] = [r for r in ledger("volumes.csv") if r["calibration"] == "ticks" and r["lines"] == "printed"]
    assert float(row["intersection_x_km"]) == pytest.approx(math.sqrt(boundary), abs=1e-6)
    assert float(row["proximal_km3"]) == pytest.approx(near/100000, abs=1e-9)
    assert float(row["distal_km3"]) == pytest.approx(far/100000, abs=1e-9)
    assert float(row["volume_km3"]) == pytest.approx((near+far)/100000, abs=1e-9)
    assert 0 < float(row["beyond_last_tick_km3"]) < far/100000


def test_two_panels_and_graph_reading_challenges():
    records = ledger("points.csv")
    for mode in ("ticks", "frame"):
        samples = [row for row in records if row["calibration"] == mode]
        assert [r["quantity"] for r in samples] == ["distance"]*7 + ["sqrt_area"]*7
        assert [int(r["drawing"]) for r in samples if r["mark"] == "open"] == [68]
        assert sum(float(r["x_km"]) < 10 for r in samples[:7]) == 5
        results = [r for r in ledger("volumes.csv") if r["calibration"] == mode]
        assert len(results) == 8
        assert {r["lines"] for r in results if r["inside_split"] == "True"} == {
            "all-split-4", "filled-split-3"}
        assert all(float(r["volume_km3"]) < float(r["sum_untruncated_km3"]) < .044 for r in results)
        [spread] = [r for r in ledger("stroke-check.csv") if r["calibration"] == mode]
        assert int(spread["corners"]) == 256
        [value] = [float(r["volume_km3"]) for r in results if r["lines"] == "printed"]
        assert float(spread["smallest_km3"]) < value < float(spread["largest_km3"]) < .044


def test_equal_slope_or_nonpositive_hinge_rejected():
    with pytest.raises(ValueError, match="segment order"):
        figure.integrate((4, 1), (2, 1))
    with pytest.raises(ValueError, match="segment order"):
        figure.integrate((2, 1), (3, .1))
    with pytest.raises(ValueError, match="Nondecreasing"):
        figure.exponential([(2, 4), (4, 4)])
