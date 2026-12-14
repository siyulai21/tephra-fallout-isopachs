from datetime import date, datetime

import numpy as np
import pandas as pd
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


def test_paired_reanalysis_and_missing_station_days():
    transport.run(verify=True)
    both = pd.read_csv(weather.OUT/"paired-slots.csv")
    prefix = both[both.local_day <= "2008-06-02"]
    assert len(both) == 136 and len(prefix) == 128
    assert set(prefix.query("both_narrow_ge2 == 3").utc) == {
        "2008-05-28T06:00Z", "2008-05-28T12:00Z"}
    assert not prefix.both_within10_ge2.sum()
    assert not (prefix.both_with_box == 3).any()
    raw = pd.read_csv(weather.OUT/"isd-days.csv")
    counts = raw.groupby("station")[["reports", "va_observation", "va_tail_only"]].sum()
    assert counts.loc[857990].tolist() == [855, 12, 30]
    assert counts.loc[858340].tolist() == [0, 0, 0]
    assert not raw[(raw.station == 858300) & (raw.utc_date > "2008-05-05")].reports.sum()
    wet = pd.read_csv(weather.OUT/"rain-gust.csv")
    may = wet[wet.position == "village"].set_index("local_day")
    assert (may.hours == 24).all()
    assert list(may.loc["2008-06-01":"2008-06-03", "rain_mm"]) == [0, 7, 26.1]
    assert list(may.loc["2008-06-01":"2008-06-03", "peak_gust_10m_mps"]) == [9.3, 14.3, 15.8]
    assert may.at["2008-06-02", "peak_gust_10m_prior_hour_mps"] == 14.9
    assert (wet.peak_gust_10m_mps != wet.peak_gust_10m_prior_hour_mps).sum() == 27


def test_swath_pairing_and_parallax_direction():
    mod.run(verify=True)
    rows = pd.read_csv(mod.OUT/"offsets.csv")
    trials = rows[rows.target == "village"]
    assert len(rows) == 182 and trials.image_id.nunique() == 72
    terra = trials[trials.image_id == "05-28-Terra"].iloc[0]
    assert terra.candidates == 1 and terra.start_utc == "2008-05-28T14:25Z"
    assert terra.shift_4km == pytest.approx(2.7764)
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


def test_scene_count_and_contrary_controls():
    transect.run(verify=True)
    all_rows = pd.read_csv(mod.OUT/"transects.csv.gz")
    assert len(all_rows) == 91*6*2*3
    reference = all_rows[(all_rows.metric == "minimum") & (all_rows.level == 170)]
    base = reference[reference.height_km == 0]
    assert base.groupby("image_id").centre.nunique().max() == 1
    images = base.drop_duplicates("image_id")
    assert len(images) == 72
    blocked = images[images.visible == "blocked"]
    assert (len(blocked), blocked.at_centre.sum()) == (33, 30)
    early = reference[reference.image_id == "05-28-Terra"]
    assert early.centre.tolist() == [192, 189, 173, 127, 188, 169]
    assert early.left_km.tolist() == [-3.5, -2.5, -.5, 2.5, -1., .5]
    assert not reference[reference.image_id == "05-28-Aqua"].at_centre.any()
