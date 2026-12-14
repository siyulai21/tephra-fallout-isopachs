from collections import Counter
from hashlib import sha256
import json

import pytest

from benchmarks.european_airfall import read_csv
from benchmarks import pacific_hoei_southern as southern


def read(name):
    return read_csv(southern.OUTPUT / f"{name}.csv")


def test_native_derivation_and_table_signatures():
    outputs = southern.build()
    for path, body in outputs.items():
        assert path.read_bytes() == body
    doc = json.loads(outputs[southern.OUTPUT / "provenance.json"])
    assert doc["tables_sha256"] == {
        p.name: sha256(b).hexdigest() for p, b in outputs.items() if p.suffix == ".csv"
    }
    assert doc["literal_west_minimum_m"] > 7e6
    assert 9400 < doc["printed_176_m"] < 9450
    assert doc["withheld_rms_m"] == 84.91
    assert doc["untrained_comparisons"] == 8
    assert doc["untrained_max_m"] < doc["withheld_max_m"] < 140


def test_same_twenty_field_locations_and_anchors():
    rows = {r["card"]: r for r in read("positions")}
    assert len(rows) == 20
    assert set(rows) == set(southern.STATIONS)
    assert Counter(r["role"] for r in rows.values()) == {
        "unlisted": 15, "scattered": 1, "dark scoria": 2, "eroded margin": 1, "truncated": 1,
    }
    assert [r["card"] for r in rows.values() if r["withheld_m"]] == list(southern.ANCHORS)
    assert rows["A01"]["f_value"] == "138.79091"
    assert rows["A01"]["anchor"] == "False"
    assert float(rows["A01"]["difference_m"]) < 45
    assert rows["A03"]["chart_id"] == "021108-3"
    assert rows["B10"]["map_id"] == "021112-03"
    assert rows["B10"]["chart_id"] == "041126-1"
    assert rows["B09"]["map_id"] == rows["B09"]["chart_id"] == "021124-02"


def test_registration_disagrees_with_bar_and_bad_longitude():
    models = {r["setting"]: float(r["rms_on_eight_m"]) for r in read("registration")}
    assert Counter(r["setting"] for r in read("alternatives")) == dict.fromkeys(models, 20)
    assert models["eight"] < models["plus_summit"] < 65
    assert min(models[k] for k in ["bar_Tokyo", "bar_WGS84", "plus_176"]) > 800
    assert models["plus_176"] > 1500


def test_dark_akatsuka_and_map_sites_carry_incompatible_a():
    nearest = {r["comparison"]: r for r in read("comparisons")
               if r["card"] == "B09" and r["rank"] == "1"}
    assert nearest["1984"]["key"] == "B105"
    assert nearest["1984"]["name_or_panel"] == "A040"
    assert nearest["KML"]["key"] == "87"
    assert nearest["KML"]["a_field"] == "0"
    assert nearest["1984"]["a_field"] == "2"
    for key in ("KML", "1984"):
        assert 300 < float(nearest[key]["metres"]) < 335
        assert abs(float(nearest[key]["sequence_or_HS_cm"]) - 30) < 0.2


def test_preserved_thicknesses_and_graphical_ranges():
    depths = read("graphic-depths")
    by_image = {r["image"]: r for r in depths}
    assert [r["depth_cm"] for r in depths if r["station"] == "B07"] == ["18.451", "17.811"]
    assert [r["depth_cm"] for r in depths if r["station"] == "A10"] == ["10.714", "10.595"]
    assert not any(r["station"] in {"B08", "B10"} for r in depths)
    aka, = (r for r in depths if r["station"] == "B09")
    assert aka["depth_cm"] == "28.386"
    assert (aka["graphic_low_cm"], aka["graphic_high_cm"]) == ("24", "32")
    sketch = [r for r in depths if r["station"] == "CB18"]
    assert len(sketch) == 8
    assert [r["west_from_first_m"] for r in sketch][::7] == ["0.0", "57.963"]
    assert min(float(r["depth_cm"]) for r in sketch) < 90
    assert 285 < max(float(r["depth_cm"]) for r in sketch) < 286
    assert float(by_image["KA14-2c"]["depth_cm"]) == pytest.approx(286.869)


def test_tarobo_site_and_datum_choices():
    sites = {r["source"]: r for r in read("tarobo")}
    for chosen, other in [("JA96 CB18", "JA96 modern"), ("YA16 Stop 2", "YA16 Tokyo")]:
        assert float(sites[chosen]["kml2_m"]) < 30
        assert float(sites[other]["kml2_m"]) > 450
    assert sites["1984 B055"]["b057_m"] == "282.64"
    assert sites["GSJ 011130-1"]["kml2_m"] == "73.78"


def test_chemical_table_matches_independent_reader_and_rounding():
    data = read_csv(southern.SOURCE / "chemistry.csv")
    assert len(data) == 22
    lines = [" ".join([r["sample"].split()[0], *list(r.values())[3:]]) for r in data]
    assert sha256(("\n".join(lines)+"\n").encode()).hexdigest() == (
        "486da374d55c4e3ed94ba0919adb1e983afd7ce7d92291069f8a643bcee36c61"
    )
    result = read("chemistry-check")
    assert all(r["consistent"] == "True" for r in result)
    assert len(result) == 23
    assert [r["SO3_added"] for r in result[-2:]] == ["", "0.11"]
    assert result[0]["source"] == "250 m W of Dainichi-do"
    assert result[0]["material"] == "Whole rock, scoria IV"
    assert result[0]["silica_norm_print"] == "51.7"
    assert result[0]["silica_norm_from_print"] == "51.7588"
    assert result[6]["horizon"] == "S-22 Yu-2"
    assert result[9]["horizon"] == "S-18"
