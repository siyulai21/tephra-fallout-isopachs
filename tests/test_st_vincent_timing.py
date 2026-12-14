"""Keep conflicting clocks, uncertain boundaries and conversion failures inspectable."""
from datetime import datetime
from hashlib import sha256

from benchmarks import st_vincent_timing as st


def table(name):
    return st.rows((st.OUT / name).read_bytes())


def test_station_clocks_and_two_editions():
    d = {k: (st.OUT / k).read_bytes() for k in st.EDITION}
    assert {k: sha256(v).hexdigest() for k, v in d.items()} == st.EDITION
    for name, data in st.products(d).items():
        assert (st.OUT / name).read_bytes() == data
    assert len(table("sparks-s2.csv")) == 40
    assert table("sparks-s2.csv")[4]["utc"] == "2021-04-09T22:10:42Z"
    windows = table("taylor-t4.csv")
    assert len(windows) == 35
    assert windows[13]["latest_end_utc"] == "2021-04-11T00:37Z"
    assert windows[28]["latest_end_utc"] == "2021-04-14T02:32Z"
    for r in windows:
        raw = st.dates(r["start_printed"], r["end_printed"])
        assert raw == tuple(datetime.strptime(r[key], st.STAMP)
                            for key in ("utc", "earliest_end_utc", "latest_end_utc"))
    data = table("event-comparison.csv")
    assert len(data) == 30
    assert {r["event"]: int(r["sparks_minus_cole_min"]) for r in data
            if r["sparks_minus_cole_min"] != "0"} == {"1": -5, "13": 20, "22": 9}
    u2 = [r for r in data if r["unit"] == "U2"]
    assert [int(r["event"]) for r in u2] == list(range(7, 13))
    assert [int(r["nearest_abi"]) for r in u2] == list(range(6, 12))
    assert [int(r["abi_minus_cole_spike_min"]) for r in u2] == [9, 7, 7, 7, 8, 4]
    assert [int(r["abi_minus_cole_plume_min"]) for r in u2] == [-6, -6, -1, 1, -5, -6]
    assert all(float(r["cole_spike_minutes"]) == float(r["s2_spike_minutes"])
               for r in data if r["cole_spike_minutes"])
    assert data[1]["cole_plume_end_utc"] == "2021-04-10T04:30Z"
    assert data[-1]["cole_plume_utc"] == "" and data[-1]["unit"] == "-"


def test_printed_seismic_ink_and_sample_clocks():
    ink = table("rsam-columns.csv")
    for article, earlier, rising, crest in (("cole", 621, 622, 626), ("joseph", 887, 888, 891)):
        marks = {int(r["x_px"]): r for r in ink if r["figure"].startswith(article)
                 and r["event"] == "13"}
        assert abs(float(marks[earlier]["cole_x"]) - rising) < 1.5
        assert abs(float(marks[earlier]["sparks_x"]) - crest) < 1.5
        for k in ("ink_60_px", "ink_90_px", "ink_120_px"):
            assert int(marks[earlier][k]) < int(marks[rising][k]) < int(marks[crest][k])
    a, b, c, d, e = table("collection-overlap.csv")
    assert a["until_utc"] == b["from_utc"] == "2021-04-10T09:40Z"
    assert b["until_utc"] == c["from_utc"] == "2021-04-10T16:00Z"
    assert c["until_utc"] == "2021-04-10T18:00Z"
    assert d["station"] == e["station"] == "BB_02"
    assert d["abi_starts"] == "" and e["abi_starts"] == "25"
    assert d["possible_abi_window_overlap"] == e["possible_abi_window_overlap"] == "25"


def test_cross_table_volumes():
    v = table("volume-check.csv")
    assert len(v) == 16
    assert {(r["unit"], r["statistic"], r["residual_Mm3"])
            for r in v if r["exceeds_rounding"] == "True"} == {
        ("U1", "50", "5.80"), ("U3", "95", "-4.36")}
