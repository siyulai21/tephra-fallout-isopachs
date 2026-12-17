"""Synthetic code groups only. External station records are not test fixtures."""

from datetime import datetime, timedelta
import gzip
import json
from xml.etree import ElementTree

import pytest

from benchmarks import calbuco_timing as station
from benchmarks.calbuco_timing_figure import chart


def synthetic_synop(text, extra=""):
    remark = f"REMSYN{len(text):03}{text}EQD"
    return (f"{len(extra + remark):04}877650999992015043015004-40000-071000FM-12".ljust(105)
            + extra + remark + "\n").encode("ascii")


def test_section_and_declared_length():
    sample = "87765 96120 333 96104 444 96120 555 96120="
    line = synthetic_synop(sample).decode()
    assert station.remark(line, "SYN") == ("", sample)
    assert station.section3(sample) == ["96104"]
    assert station.section3("333 555 96120") == []
    assert station.section3("96120") is None
    with pytest.raises(ValueError, match="Truncated"):
        station.remark(line[:-10], "SYN")


def test_coexisting_codes_and_trace():
    line = synthetic_synop("87765 69901 333 96120 96104 99357=", "AA106000021")
    _, _, obs, _ = station.parse(gzip.compress(line), station.BRC)
    row = obs[datetime(2015, 4, 30, 15)]
    assert row["deposition"] and row["aloft"] and row["cloud_nw"]
    assert row["traces"] == row["raw_traces"] == [6]
    with pytest.raises(ValueError, match="Repeated"):
        station.parse(gzip.compress(line * 2), station.BRC)
    with pytest.raises(ValueError, match="Station"):
        station.parse(gzip.compress(line), station.CPC)


def test_exclude_unplaced_and_placeholder():
    for text, flag in [("87765 96120", "unplaced"), ("BUFR", "placeholder")]:
        _, _, syn, _ = station.parse(gzip.compress(synthetic_synop(text)), station.BRC)
        row = next(iter(syn.values()))
        assert row[flag] and not row["deposition"] and not row["section"]


@pytest.mark.parametrize("tokens,ash,wet", [
    ("BLDU VA", "VA", False), ("VCVA", "VCVA", False), ("BLVA", "BLVA", False),
    ("DZBR", None, True), ("DZVA", "DZVA", True),
])
def test_distinct_weather_and_remarks(tokens, ash, wet):
    result = station.aviation(f"METAR SAZS 300300Z {tokens} Q1010 REVA RMK VA", station.VISIT)
    assert (result["ash"], result["drizzle"], result["recent"]) == (ash, wet, True)


def test_clock_and_unknown_spelling():
    report = "SAZS 300300 VCVA Q1010"
    assert station.aviation(report, station.VISIT, allow_missing_z=True)["missing_z"]
    with pytest.raises(ValueError, match="Report time"):
        station.aviation(report, station.VISIT)
    with pytest.raises(ValueError, match="Report time"):
        station.aviation(report, station.ONSET, allow_missing_z=True)
    with pytest.raises(ValueError, match="Unhandled ash"):
        station.aviation("SAZS 300300Z XXVA Q1010", station.VISIT)


def test_local_day_partitions_and_boundary():
    periods = list(station.WINDOWS.values())
    assert periods[0][0] == station.START and periods[-1][1] == station.END
    assert all(l[1] == r[0] for l, r in zip(periods, periods[1:]))
    assert station.ONSET - station.OFFSET == datetime(2015, 4, 30, 13, 8)
    sample = {station.VISIT + timedelta(hours=i): i for i in range(-1, 25)}
    sample[station.ONSET] = "onset"
    assert list(station.select(sample, *periods[3]).values()) == list(range(14))
    assert list(station.select(sample, *periods[4]).values()) == [*range(14, 24), "onset"]


def test_archive_gaps_and_body_differences():
    first = {1: dict(body=["VA"], ash="VA"), 2: {}, 3: dict(body=["DZ"], ash=None)}
    other = {1: dict(body=[], ash=None, missing_z=True), 4: dict(missing_z=False),
             3: dict(body=["DZBR"], ash=None, missing_z=False)}
    assert station.overlap(first, other) == dict(shared=2, noaa_only=1, iem_only=1, body_disagreements=2,
                                                ash_disagreements=1, iem_missing_z=1)


def test_public_summary_and_chart():
    summary = json.loads((station.FOLDER / "weather.json").read_bytes())
    station.verify(summary)
    year = summary["utc_months"]["bariloche"]
    assert [sum(m[k] for m in year) for k in ("reports", "section", "deposition", "aloft", "unplaced")] == [
        2859, 2585, 1608, 83, 6]
    assert not any(m["aloft"] for m in year[5:])
    svg = chart(summary)
    assert ElementTree.fromstring(svg).tag == "{http://www.w3.org/2000/svg}svg"
    assert svg == (station.FOLDER / "reports.svg").read_text()
    summary["iem_april30"][15] = "VA"
    with pytest.raises(ValueError):
        station.verify(summary)


def test_wrong_edition_stops_before_decoding(tmp_path):
    (tmp_path / "isd-history.csv").write_bytes(b"wrong edition")
    with pytest.raises(ValueError, match="Changed source"):
        station.sources(tmp_path)
