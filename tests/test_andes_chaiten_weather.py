from datetime import date, datetime

import numpy as np
import pytest

from benchmarks import andes_chaiten_modis as mod
from benchmarks import andes_chaiten_fetch_weather as fetch
from benchmarks import andes_chaiten_transects as transect
from benchmarks import andes_chaiten_transport as transport
from benchmarks import andes_chaiten_weather as weather


def test_registered_weather_sources_are_separate_and_local(monkeypatch, tmp_path):
    groups = [fetch.select([k]) for k in ("wind", "satellite", "notes")]
    assert [len(x) for x in groups] == [24, 76, 12]
    assert len({r["file"] for group in groups for r in group}) == 112
    monkeypatch.setattr(fetch, "ROOT", tmp_path/"repository")
    with pytest.raises(ValueError):
        fetch.fetch(tmp_path/"repository"/"data", local=True)
    assert fetch.fetch(tmp_path, groups=["notes"], local=True) == {"missing": 12}


def test_utc_offset_and_direction_convention():
    assert weather.chile_day(datetime(2008, 5, 28, 3, 59)) == date(2008, 5, 27)
    assert weather.chile_day(datetime(2008, 5, 28, 4)) == date(2008, 5, 28)
    assert weather.towards(159) == 339
    assert weather.aligned(359) and weather.aligned(1)
    assert not weather.aligned(159)
    assert transport.delta(1) == pytest.approx(21.735759, abs=.00001)
    flags = transport.classify(np.array([2., 0., 1.9999, 5.]), np.full(4, 339.),
                               np.array([True, True, True, False]))
    assert flags["narrow"].tolist() == [True, False, True, False]
    assert flags["calm"].tolist() == [False, True, False, False]
    assert flags["narrow_ge2"].tolist() == [True, False, False, False]


def test_spread_box_checks_entire_rectangle():
    assert transport.vector_box(-2., 5., 1., 1.)
    assert not transport.vector_box(-2., 5., 3., 1.)
    # All four corner speeds can exceed 2 while the nearest point on an edge does not.
    assert np.hypot(.5, 1.99) > 2
    assert not transport.vector_box(0., 2.5, .5, .51, halfwidth=45)
    assert transport.vector_box(0., 2.5, .5, .5, halfwidth=45)


def test_status_qa_and_vulnerability_to_remark_only_tokens():
    def observed(wind):
        return weather.isd_wind(" "*60+wind)
    assert observed("1591N00205") == ("directed", 339., 2.)
    assert observed("1591V00205") == ("variable", None, 2.)
    assert observed("9999C00001") == ("calm", None, 0.)
    assert observed("1592N00205")[0] == observed("1591N00206")[0] == "missing"
    assert weather.igra_wind(" "*40+"  159    20") == ("directed", 339., 2.)
    assert weather.igra_wind(" "*40+"-8888    20")[0] == "missing"
    line = " "*41+"FM-15 "
    assert weather.ash_code(line+"VA Q1010 RMK") == "va_observation"
    assert weather.ash_code(line+"Q1010 RMK VA") == "va_tail_only"
    assert weather.ash_code(line+"VAN Q1010") is None
    with pytest.raises(ValueError):
        weather.ash_code(line+"VA UNKNOWN")


def test_parallax_direction():
    zenith, offset = mod.parallax(430., 4.)
    assert 34 < zenith < 35 and offset < 4*np.tan(np.radians(zenith))
    assert mod.parallax(0., 7.) == (0., 0.)
    assert mod.parallax(400., 0.)[1] == 0.
    coords = transect.coordinates()
    i, j = transect.lookup(coords, 90., 0.)
    a, b = transect.lookup(coords, 90., 3.)
    assert (j[:, 1:] > j[:, :-1]).all()
    assert (b < j).all() and abs(a-i).max() <= 1


def test_threshold_run_ties_and_gaps():
    sequence = np.zeros(len(transect.SPAN))
    none = transect.threshold(sequence, 170)
    assert none["runs"] == 0 and none["left_km"] == ""
    sequence[[38, 39, 41, 42]] = 170
    tie = transect.threshold(sequence, 170)
    assert tie["runs"] == 2 and not tie["at_centre"]
    assert (tie["left_km"], tie["right_km"]) == (-1., -.5)
    sequence[40] = 200
    assert transect.threshold(sequence, 170)["runs"] == 1
