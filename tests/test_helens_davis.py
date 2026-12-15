"""Station identity can be much clearer than the thickness measurement process."""
import csv
from pathlib import Path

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


def test_three_table_replay_from_outside_checkout_without_dependencies(tmp_path):
    import subprocess
    import sys

    command = [sys.executable, "-IS", str(Path(jd.__file__).resolve()), "--tables-only"]
    result = subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
    assert "Verified three Davis tables" in result.stdout
    assert "Plate marks and registration were not checked" in result.stdout
    output = tmp_path / "partial"
    conflict = subprocess.run(command + ["--output", str(output)], cwd=tmp_path, capture_output=True)
    assert conflict.returncode == 2
    assert not output.exists()


def test_davis_replay_catches_an_isolated_returning_change(monkeypatch):
    import sys

    import pytest

    original = Path.read_bytes

    def read_with_changed_ratio(path):
        data = original(path)
        if path == jd.AUDIT / "sample-links.csv":
            lines = data.splitlines(keepends=True)
            selected = [i for i, row in enumerate(lines) if row.startswith(b"DAVIS21,")]
            assert len(selected) == 1
            (i,) = selected
            # Preserve the size and structure. Change one digit of the final ratio.
            head, last = lines[i].rsplit(b",", 1)
            assert last[:1].isdigit()
            lines[i] = head + b"," + (b"1" if last[:1] == b"0" else b"0") + last[1:]
            data = b"".join(lines)
        return data

    monkeypatch.setattr(Path, "read_bytes", read_with_changed_ratio)
    for args in (["--tables-only"], []):
        monkeypatch.setattr(sys, "argv", ["helens_davis", *args])
        with pytest.raises(ValueError, match=r"Mismatch in sample-links\.csv"):
            jd.main()
