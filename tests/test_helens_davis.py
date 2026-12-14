"""Station identity can be much clearer than the thickness measurement process."""
import csv

from benchmarks import helens_davis as jd


def read(name):
    with (jd.AUDIT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_replay_including_native_ink():
    for name, content in jd.outputs().items():
        assert (jd.AUDIT / name).read_bytes() == content


def test_all_labelled_splits_and_non_davis_neighbors():
    rows = read("sample-links.csv")
    assert len(rows) == len({r["nearest"] for r in rows}) == 33
    assert all(r["nominal_station"] == r["nearest"] for r in rows)
    assert max(float(r["nearest_km"]) for r in rows) < .85
    davis = {r["nearest"]: r for r in rows if r["paper"].startswith("DAVIS")}
    assert len(davis) == 8
    assert davis["JD1"]["paper"] == "DAVIS1b" and davis["JD1"]["second"] == "JD2"
    assert davis["JD21"]["paper"] == "DAVIS21" and davis["JD21"]["second"] == "ZERO32"
    assert {k for k, r in davis.items() if float(r["mode2_to_depth_ratio"]) > 1} == {"JD1", "JD21"}
    assert next(r for r in rows if r["paper"] == "WOOD328")["nearest"] == "SW328"
    assert next(r for r in rows if r["paper"] == "BATE34")["nearest"] == "TB34"


def test_symbols_and_held_out_links():
    panels = read("plate-links.csv")
    assert len(panels) == 80
    endpoints = {(r["figure"], r["nominal_station"]): r for r in panels if r["role"] == "trace"}
    assert {pair for pair, r in endpoints.items() if r["mark"] == "plus"} == {("336", "JD21")}
    assert len(endpoints) == 8
    for (fig, key), r in endpoints.items():
        assert r["nominal_station"] == r["nearest"]
        assert r["second"] == ("ZERO32" if key == "JD21" else "JD2")
        assert r["held_n"] == r["held_nearest_n"] == "16"
        assert float(r["nominal_gap_km"]) < 1.3 and float(r["held_max_km"]) < 1.7
        if fig in ("2", "338"):
            assert r["mark"] == "circle"
    assert all(r["held_n"] == "1" for r in panels if r["role"] == "control")
    weak = min(panels, key=lambda r: float(r["peak_contrast"]))
    assert (weak["figure"], weak["nominal_station"], weak["role"]) == ("1", "JD11", "central")


def test_campaign_end_names_and_later_selection():
    place = {r["feature_name"]: r for r in read("place-links.csv")}
    assert place["Tucannon"]["nearest"] == "JD2"
    assert place["Louie Creek"]["nearest"] == place["Bridge Creek"]["nearest"] == "JD_UNKNOWN2"
    sites = jd.stations()
    copied = jd.borrowed(sites)
    positive = {k: r for k, r in sites.items() if r["mm"] and float(r["mm"]) > 0}
    assert len(positive) == 180
    assert set(copied) == {k for k, r in sites.items() if r["mm"] and float(r["mm"]) < .05}
    assert set(copied) & positive.keys() == {"JD1", "JD21"}
    assert copied["JD1"]["sheet_row"] == 89 and copied["JD21"]["sheet_row"] == 90
    assert {k for k, r in positive.items() if r["fixed"] == "0.0"} - set(copied) == {"TB33", "TB34"}
    assert sum(r["variable"] == "0.0" for r in positive.values()) == 10
