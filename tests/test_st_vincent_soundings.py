"""IGRA direction, date, offset and source checks for the regional comparison."""
from collections import Counter
from math import cos, radians
import xml.etree.ElementTree as ET

import pytest

from benchmarks import st_vincent_soundings as st


def table(name):
    return st.rows((st.OUT/name).read_bytes())


def key(r):
    return (r["station"], r["nominal_utc"], r["index"])


def test_soundings_and_report_dates():
    payload = {name: st.read(st.OUT / name, digest) for name, digest in st.EDITION.items()}
    for name, d in st.products(payload).items():
        assert d == (st.OUT/name).read_bytes()
    with pytest.raises(ValueError, match="outside"):
        st.recover(st.OUT)
    profiles = table("profiles.csv")
    levels = table("standard-levels.csv")
    assert Counter(r["station"][:2] for r in profiles) == {"BB": 15, "GP": 14, "TD": 32}
    assert sum(int(r["report_levels"]) for r in profiles) == 6967
    assert sum(int(r["standard"]) for r in profiles) == len(levels) == 905
    assert sum(r["zflag"] == "B" for r in levels) == 900
    assert sum(r["speed_tenths_m_s"] == "-9999" for r in levels) == 1
    assert {r["station"][:2] for r in profiles if r["nominal_utc"].startswith("2021-04-12")} == {"TD"}
    y, = [r for r in profiles if r["nominal_utc"] == "2021-04-10T00:00Z"]
    assert y["launch_utc_assumed"] == "2021-04-09T23:20Z"
    v = table("wind-vectors.csv")
    assert {r["station"][:2] for r in v if r["level_utc_if_timed"]} == {"GP"}
    p, = [r for r in v if r["station"].startswith("GP") and r["nominal_utc"] == "2021-04-10T12:00Z"
          and r["hPa"] == "150"]
    assert p["launch_utc_assumed"] == "2021-04-10T11:25Z"
    assert p["level_utc_if_timed"] == "2021-04-10T12:14:54Z"


def test_wind_components_using_angles_relative_to_destination():
    assert st.components(6, 90) == (-6, 0)
    assert st.components(6, 270) == (6, 0)
    assert st.components(6, 360) == (0, -6)
    with pytest.raises(ValueError):
        st.components(-9999, 90)
    ground = table("directions.csv")
    observations = {key(r): r for r in table("standard-levels.csv")}
    v = table("wind-vectors.csv")
    assert len(observations) == len(v)
    for r in v:
        raw = observations[key(r)]
        angle = float(raw["wind_from_deg"])+180
        speed = int(raw["speed_tenths_m_s"])/10
        if speed < 0:
            assert r["toward_deg"] == r["east_m_s"] == r["north_m_s"] == ""
            continue
        for col, target in [("east_m_s", 90.), ("north_m_s", 0.)] + [
                ("along_"+g["site"]+"_m_s", float(g["azimuth_deg"])) for g in ground
                if not g["site"].startswith(("GP", "TD"))]:
            assert abs(float(r[col]) - speed*cos(radians(angle-target))) <= .00050001
    lower = {(r["station"], r["nominal_utc"]) for r in v
             if r["hPa"] == "925" and float(r["east_m_s"]) < 0}
    upper = {(r["station"], r["nominal_utc"]) for r in v
             if r["hPa"] == "150" and float(r["east_m_s"]) > 0}
    assert (len(lower), len(upper), len(lower & upper)) == (60, 59, 58)
    assert len(table("pressure-groups.csv")) == 183
    ET.parse(st.OUT/"winds.svg")


def test_displacement_benchmark_is_not_a_constrained_transport_time():
    clocks = table("displacement-clocks.csv")
    bb = [r for r in clocks if r["reference"] == "first_TBPB_VA" and r["unit"] == "U2"]
    assert [int(r["elapsed_minutes"]) for r in bb] == [171, 99, 24]
    assert all(r["clock_utc"] == "2021-04-10T12:26Z" for r in bb)
    assert all(r["site"] == "BBM00078954" for r in bb)
    for r in clocks:
        q = float(r["km"])*1000/(int(r["elapsed_minutes"])*60)
        assert abs(q-float(r["displacement_over_time_m_s"])) <= .00050001
    u, = [r for r in clocks if r["reference"] == "SV_13_plus_4_until_utc" and r["unit"] == "U2"]
    assert (u["event"], u["elapsed_minutes"]) == ("7", "5")
