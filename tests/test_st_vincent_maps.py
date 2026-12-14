"""Current station labels, geospatial alternatives and visible-source reproduction."""
import base64
from collections import Counter
import csv
import gzip
from hashlib import sha256
import io
import json
from math import floor
import xml.etree.ElementTree as ET

from PIL import Image
import pytest

from benchmarks import st_vincent_cards as cards
from benchmarks import st_vincent_crater as crater
from benchmarks import st_vincent_evidence as evidence
from benchmarks import st_vincent_identity as identity
from benchmarks import st_vincent_panels as panels
from benchmarks import st_vincent_shoreline as shore
from benchmarks import st_vincent_windows as windows
from benchmarks.st_vincent_sources import AUDIT, SRC


def test_native_registration_and_all_panels():
    for module in (panels, evidence, identity):
        for name, expected in module.build().items():
            assert expected == (AUDIT / name).read_bytes(), name
    matches = {r["mark"]: r for r in evidence.audit("panel-matches.csv")}
    assert len(matches) == 439
    assert Counter(k.split("-")[0] for k in matches) == {
        "F1": 69, "C2": 66, "C10a": 58, "C10b": 58, "C10c": 58, "C10d": 65, "C10e": 65
    }
    assert [matches[f"C10{k}-S28"]["map_mm"] for k in "abcde"] == ["4", "12", "3", "2?", "20"]
    assert all(matches[f"C10{k}-S28"]["within_control_hull"] == "yes" for k in "abcde")
    checks = json.loads((AUDIT / "locator-tests.json").read_bytes())
    for mark, item in checks["full_and_anchor_deletions"].items():
        if mark.endswith("-S28"):
            assert item["nearest_S1"] == [28]
            assert item["largest_nearest_m"] < 85 < 1140 < item["smallest_next_m"]
    candidates = checks["S1_73_coordinates"]
    assert candidates["distinct_alternatives"] == 150
    for panel in ("F1", "C2"):
        result = candidates["checks"][panel]
        assert result["printed"]["distance_m"] > 3400
        assert result["best_change"]["distance_m"] > 800
    assert checks["F1"]["west"]["n"] == 41
    assert checks["F1"]["west"]["F1_dE_m"][1] < -440
    assert checks["F1"]["west"]["Vincent45_residual_m"][1] > 190


def test_colour_and_section_counterevidence():
    colours = {r["mark"]: r for r in evidence.audit("colour-check.csv")}
    assert len(colours) == 154
    for unit in ("U1", "U2"):
        assert {int(r["S1_row"]) for r in colours.values() if r["unit"] == unit} == set(range(1, 78))
        assert colours[f"S2{unit[-1]}-S73"]["status"] == "separate"
    assert colours["S21-S28"]["closest_bar_cm"] == "4.02"
    assert (colours["S21-S75"]["status"], colours["S21-S75"]["closest_bar_cm"]) == ("touching", "49.87")
    assert colours["S22-S69"]["S1_cm"] == "0"
    assert float(colours["S22-S69"]["closest_bar_cm"]) > 13
    profiles = {r["section"]: r for r in evidence.audit("section-comparison.csv")}
    assert len(profiles) == 9
    assert profiles["C2-32"]["possible_S1"] == "40"
    assert profiles["C2-2"]["U1_drawn_mm"] == ""
    assert profiles["C2-602"]["U2_drawn_mm"] == "79.3"


def test_every_station_card_contains_the_original_pixels():
    ns = {"s": "http://www.w3.org/2000/svg"}
    href = "{http://www.w3.org/1999/xlink}href"
    for name, payload in cards.assets():
        assert (cards.OUT / name).read_bytes() == payload, name
    with (cards.OUT / "index.csv").open(newline="") as f:
        register = list(csv.DictReader(f))
    assert len({r["mark"] for r in register}) == len(register) == 604
    assert len({(r["sheet"], r["locator"]) for r in register}) == len(register)
    for sheet, (plate, _) in cards.SHEETS.items():
        doc = ET.parse(cards.OUT / f"{sheet}.svg")
        with Image.open(SRC / panels.ORIGINALS[plate]) as source:
            original = source.convert("RGB")
        items = [r for r in register if r["sheet"] == f"{sheet}.svg"]
        assert len(doc.findall(".//s:image", ns)) == len(items)
        for row in items:
            group = doc.find(f"./s:g[@id='{row['mark']}']", ns)
            assert group is not None and row["locator"] in [e.text for e in group.findall("s:text", ns)]
            image = group.find(".//s:image", ns).attrib[href]
            header, encoded = image.split(",", 1)
            assert header == "data:image/png;base64"
            x, y = [floor(float(row[k]) + .5 - w/2) for k, w in zip(("x", "y"), cards.CROP, strict=True)]
            expected = original.crop((x, y, x + cards.CROP[0], y + cards.CROP[1]))
            with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as im:
                assert im.size == cards.CROP and im.tobytes() == expected.tobytes(), row
    for plate, original in panels.ORIGINALS.items():
        doc = ET.parse(cards.OUT / f"{plate}-map.svg")
        embedded = doc.find("s:defs/s:image", ns).attrib[href].split(",", 1)[1]
        assert base64.b64decode(embedded, validate=True) == (SRC / original).read_bytes()


def test_vent_and_boundary_artifacts():
    registered = json.loads((AUDIT / "vent-registration.json").read_bytes())
    assert registered["positions"] == crater.origins()
    assert 900 < registered["positions"]["F1_2021_crater"]["offset_from_PEST_m"] < 1000
    for key in ("G3", "G7"):
        check = registered["terrain_registration"][key]
        assert check["furthest_half_shift_m"] < 20
        assert check["robust"]["all"]["patches"] > 1000
    assert windows.figure() == windows.FIG.read_bytes()
    actual = shore.geometry(shore.grid(2020))
    assert actual == gzip.decompress(shore.MASK.read_bytes())
    checks = json.loads((AUDIT / "coast-check.json").read_bytes())
    assert sha256(actual).hexdigest() == checks["geometry_sha256"]
    assert checks["WC20"]["polygons"] == 37
    assert checks["WC20"]["holes"] == 5
    assert list(shore.BOUNDS) == checks["WGS84_bounds_WSEN"]
    for year in ("WC20_m", "WC21_m"):
        assert {r["sample"] for r in evidence.audit("coast-sites.csv") if float(r[year]) < 0} == {"4", "76"}
    invalid = shore.grid(2021)
    invalid[0, 0] = True
    with pytest.raises(ValueError, match="offshore"):
        shore.lines(invalid)


def test_independent_summit_scenes_and_comparison():
    from benchmarks import st_vincent_summit as summit
    from benchmarks.st_vincent_sources import csv_rows

    ranges = summit.register("ranges")
    scenes = summit.register("scenes")
    assert len(summit.register("queries")) == 8
    assert len(scenes) == len({r["id"] for r in scenes}) == 151
    assert all(r["url"].startswith("https://sentinel-cogs.s3.us-west-2.amazonaws.com/") for r in ranges)
    assert len(ranges) == 2 * (151 + 6)
    rows = evidence.audit("origin/scene-check.csv")
    for row, scene in zip(rows, scenes, strict=True):
        assert row["id"] == scene["id"]
        counts = [int(row[f"class_{i}"]) for i in range(12)]
        assert sum(counts) == int(row["cells"]) == 2900
        assert sum(counts[8:]) == int(row["classes_8_through_11"])
        assert (row["retain_tci"] == "yes") == (sum(counts[8:]) < 725)
    assert [r["id"] for r in rows if r["retain_tci"] == "yes"] == [
        r["id"] for r in ranges[::2] if r["asset"] == "visual"]
    assert csv_rows(summit.comparisons()) == (summit.OUT / "position-check.csv").read_bytes()
    assert (summit.OUT / "summit.svg").read_bytes() == summit.figure()
    assert {r["name"] for r in summit.comparisons() if r["sep_pale_offset_m"] > 700} == {
        "F1_2021_crater", "S2_volcano"}
