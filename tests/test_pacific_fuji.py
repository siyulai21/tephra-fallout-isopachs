"""Trace Fuji fitted and excluded observations back to preserved primary sources."""
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json

from PIL import Image
import pytest

from benchmarks.pacific_fuji import CASES, ROOT, Fuji, build, read_csv, registry
from benchmarks.pacific_fuji_context import HOLDS, TERRAIN, chart_readings, context_position
from benchmarks.pacific_fuji_history import crosswalk, files as history_files
from benchmarks.pacific_fuji_miyaji import bounds, layers, link_logs, maps
from benchmarks.pacific_fuji_ohnuma import chart, coordinates, readings, source as ohnuma_source
from benchmarks.pacific_fuji_osawa import sources as osawa_sources
from benchmarks.pacific_fuji_registration import FRAMES, receipt
from benchmarks.pacific_fuji_sources import FOLDER, coordinate
from benchmarks.pacific_fuji_trenches import SCALES, STATIONS, read_edges, scale, trench_checks
from benchmarks.pacific_fuji_visual import ORIGINALS, marked_panel

# Reviewed, measurements, minima, maxima, intervals, archive, chemistry, fitting SHA-256.
SURVEYS = {
    "fuji-s22": (375, 124, 2, 0, 8, 84, 22, "e601ff8a41706952787d721289a7505efb303cb9d96ec9467292f431d6a92358"),
    "fuji-s18": (283, 71, 2, 0, 13, 24, 22, "caf36c7522e8b92ae2176aee1c925c0c1d0c17a70f02e8f905de61ed30e8396e"),
    "fuji-osawa": (322, 117, 2, 2, 1, 43, 4, "1ad2164d7cfa73e75b67aad24d8c25e04a8236b178d293815cfacc7b0f9b85bc"),
}
BEFORE_OHNUMA = {
    "fuji-s22": "76f67e3071ed6491016f76585d40cbef447a0e602433401c98e709aa3e2e49b8",
    "fuji-s18": "89ff2b9117b77063fddc6e9e1aeaf2b75afd8fbac7b7a362ac23ec55cc9dd484",
}
# Fitted bytes from the independent pre-Miyaji survey.
EARLIER = {
    "fuji-s22": "af1c4509d961810296094d8448264d139aefdb3442bf9316135ca95d501d98cf",
    "fuji-s18": "30a2fff896f3121c211f113ffd92e6585f26159ebe6dc311f992758f4da1f902",
    "fuji-osawa": "2dae27934880dbe0f5777debfe5c244919440a08879eb096bee41e4181825ea3",
}


@pytest.fixture(scope="module")
def source():
    return Fuji()


@pytest.fixture(scope="module")
def ledgers():
    return {s: {r["id"]: r for r in read_csv(ROOT/"data/audits"/s/"localities.csv")} for s in CASES}


def csv_rows(payload):
    return list(csv.DictReader(StringIO(payload.decode("utf-8-sig"))))


@pytest.mark.parametrize("slug", SURVEYS)
def test_replay_and_observations(source, slug, ledgers, tmp_path):
    output = build(slug, survey=source, proposal_dir=tmp_path)
    for path, payload in output.items():
        if tmp_path not in path.parents:
            assert path.read_bytes() == payload, path
    data = ROOT/"data"
    info = registry(slug)
    fits = output[data/info["file"]]
    fitting = csv_rows(fits)
    reported = csv_rows(output[data/info["reported_file"]])
    archive = json.loads(output[data/info["archive_evidence"]])["sites"]
    chemistry = csv_rows(output[data/"audits"/slug/"chemistry.csv"])
    meta = json.loads(output[data/info["audit"]])
    ledger = ledgers[slug]
    counts = Counter(r["Kind"] for r in reported)
    assert (len(ledger), counts["measurement"], counts["lower_limit"], counts["upper_limit"], counts["interval"],
            len(archive), len(chemistry), sha256(fits).hexdigest()) == SURVEYS[slug]
    assert counts == meta["reported_events"]
    assert [r["loc"] for r in list(ledger.values())[:233]] == list(map(str, range(1, 234)))
    assert {r["site_id"] for r in ledger.values() if r["page_626"]} == source.summit.keys()
    assert {r["site_id"] for r in ledger.values() if r["sheet_732"]} == source.latest.keys()
    assert len({(r["Lon"], r["Lat"]) for r in fitting}) == len(reported) == meta["rows_fitted"]
    assert [r["EvidenceID"] for r in fitting] == [k for k, v in ledger.items() if v["kind"]]
    assert {r["id"] for r in archive}.isdisjoint(r["EvidenceID"] for r in fitting)
    for sample in chemistry:
        r = ledger[sample["link_id"]]
        assert sample["sample_id"] in r["chemical_samples"].split(" | ")
        assert sample["linked_site_id"] == r["site_id"]
    for line, (f, r) in enumerate(zip(fitting, reported, strict=True), 2):
        key = r["EvidenceID"]
        assert int(ledger[key]["accepted_csv_line"]) == line
        assert f["EvidenceID"] == key == ledger[key]["accepted_id"]
        assert (r["Lon"], r["Lat"]) == (ledger[key]["longitude"], ledger[key]["latitude"])
        assert 138 < float(r["Lon"]) < 140 and 35 < float(r["Lat"]) < 36
        if r["Kind"] == "lower_limit":
            assert not r["Thickness"] and f["Kind"] == "measurement"
            assert f["Thickness"] == f["Reported_lower_limit_cm"] == r["Limit_cm"]
        else:
            assert {k: f[k] for k in r} == r
            assert not f["Reported_lower_limit_cm"]
    plan = json.loads(output[data/"audits"/slug/"sensitivity-plan.json"])
    assert plan["without-historical"]["fitting_sha256"] == EARLIER[slug]
    if slug in BEFORE_OHNUMA:
        assert plan["without-ohnuma"]["fitting_sha256"] == BEFORE_OHNUMA[slug]
    if slug == "fuji-osawa":
        earlier = osawa_sources()[1]["earlier_edition"]
        for col in ("fitting", "reported"):
            expected = earlier["digests"][f"fuji-osawa-gsj-{col}.csv"]
            assert plan[earlier["reproduce_observations"]][f"{col}_sha256"] == expected
    principal = {r["EvidenceID"]: r for r in reported}
    for name, spec in plan.items():
        path = tmp_path/"variants"/slug
        alt = output[path/(name+"-reported.csv")]
        assert sha256(alt).hexdigest() == spec["reported_sha256"]
        assert sha256(output[path/(name+"-fitting.csv")]).hexdigest() == spec["fitting_sha256"]
        rows = {r["EvidenceID"]: r for r in csv_rows(alt)}
        assert len(rows) == spec["n"]
        assert rows.keys() == (principal.keys() | spec.get("changes", {}).keys()) - set(spec.get("omitted", []))
        for key, r in rows.items():
            moved = key in spec.get("relocated", {})
            prefix = "alternate_" if moved else ""
            assert (r["Lon"], r["Lat"]) == (ledger[key][prefix+"longitude"], ledger[key][prefix+"latitude"])
            if moved:
                assert [r["Lon"], r["Lat"]] == spec["relocated"][key]
                allowed = {"koyama-heights": {"KO98-58", "KO98-77"}, "anmoyama-charcoal": {"FJ702-006"},
                           "older-map-locations": {"YA20-O038", "YA20-O082"}}
                assert (name == "historical-wgs84" and key.startswith("MY88-")) or key in allowed.get(name, set())
            if key not in spec.get("changes", {}):
                ignored = {"Vent Lon", "Vent Lat", "Lon", "Lat"}
                assert {k: v for k, v in r.items() if k not in ignored} == {
                    k: v for k, v in principal[key].items() if k not in ignored}


def test_source_coordinates_and_duplicated_samples(source, ledgers):
    assert source.vent == (138.730920105, 35.362832811)
    assert coordinate("138.73843000000001E") == "138.73843"
    with pytest.raises(ValueError, match="precision"):
        coordinate("138.7384309")
    for rows in ledgers.values():
        assert rows["FJ702-093"]["longitude"] == "138.73843"
        assert rows["FJ702-096"]["longitude"] == "138.72567"
        assert rows["FJ702-176"]["longitude"] == "138.6877"
        assert float(rows["FJ702-176"]["longitude_702"]) > 138.79
    for slug in ("fuji-s22", "fuji-s18"):
        alias = ledgers[slug]["FJ732-40"]
        assert alias["reading"] == "duplicate" and not alias["kind"]
        assert alias["accepted_id"] == "FJ702-175"
        assert alias["source_value_cm"] == ledgers[slug][alias["accepted_id"]]["value_cm"]


def test_summit_conflicts_and_competing_facies(ledgers):
    k, m, o = (ledgers[s] for s in CASES)
    assert all(k[key]["reading"] == "attribution_uncertain" for key in ("FJ702-056", "FJ626-04"))
    assert [k["FJ702-055"][f] for f in ("value_cm", "beds_626_cm")] == ["340", "220+30+40+50"]
    assert k["FJ702-095"]["reading"] == "unclear_thickness"
    assert o["FJ702-055"]["kind"] == ""
    for key, (original, selected) in {
        "FJ702-056": ("390", "410"), "FJ702-060": ("350", "100"), "FJ702-092": ("490", "400"),
        "FJ626-18": ("490", "270"), "FJ702-125": ("70", "76"),
    }.items():
        assert (m[key]["source_value_cm"], m[key]["value_cm"]) == (original, selected)
    assert m["FJ626-19"]["kind"] == "lower_limit" and m["FJ626-19"]["beds_626_cm"] == "200+150+?"
    assert o["FJ626-18"]["kind"] == "lower_limit" and o["FJ626-18"]["beds_626_cm"] == ">500+350+>150"
    assert o["FJ626-10"]["value_cm"] == "1464"
    assert k["FJ702-127"]["value_cm"] == "90" and not k["FJ702-212"]["kind"]
    assert m["FJ702-173"]["kind"] == "lower_limit" and "KF10" in m["FJ702-173"]["chemical_samples"]
    assert m["FJ702-173"]["value_cm"] == "80" and not m["FJ702-173"]["thickness_702_cm"]
    assert m["FJ702-143"]["reading"] == "attribution_uncertain" and not m["FJ702-143"]["kind"]
    assert m["YA20-F31-022"]["reading"] == "unresolved_horizon"
    for site in ("194", "200"):
        row = o["FJ702-"+site]
        assert (row["source_value_cm"], row["kind"], row["value_cm"]) == ("tr", "upper_limit", "2")
    assert o["FJ702-193"]["reading"] == "occurrence_only"


def test_native_formula_and_reassigned_beds(source, ledgers):
    old, new = source.formulas
    assert (old["cell"], new["cell"], new["xml"]) == ("D37", "D36", "xl/worksheets/sheet32.xml")
    assert "B39*B40" in new["formula"]
    for f in (old, new):
        assert f["published_cm"] == 82 and f["beds_cm"] == [16, .5, 21, .5, 17, 15, 21]
        assert f["bottom_cm"] - f["top_cm"] == sum(f["beds_cm"]) == 91
    s18 = ledgers["fuji-s18"]["FJ702-124"]
    assert (s18["source_value_cm"], s18["unit_601_cm"], s18["unit_732_cm"], s18["value_cm"]) == ("82", "82", "82", "91")
    for path, payload in history_files(source).items():
        assert path.read_bytes() == payload
    cross = crosswalk(source)
    assert len({r["id"] for r in cross}) == 22
    assert Counter(r["decision"] for r in cross) == {
        "same assignment": 37, "reassigned": 9, "no target": 6, "deeper section": 1}
    itazuma = [r for r in cross if r["id"] == "FJ702-109"]
    assert [(r["bed_cm_601"], r["clast_cm_601"], r["label_732"]) for r in itazuma] == [
        ("11", "4.4", "S-22"), ("11", "2.8", "S-18")]


def test_calibration_and_original_pixels(ledgers):
    for p in SCALES:
        assert max(abs(float(v)) for v in scale(p)["check_errors_cm"].split(" / ")) <= 1.015
    assert read_edges("12", 175, 201)[:2] == (15, 20)
    assert read_edges("8", 242, (254, 290))[:2] == (6, 35)
    with pytest.raises(ValueError, match="Unresolved layer"):
        read_edges("8", 242, 245)
    readings = trench_checks()
    assert len(readings) == 10 and sum(r["use"] == "interval" for r in readings) == 9
    assert sum("second_detail_cm" in r for r in readings) == 8
    held = ledgers["fuji-s18"]
    assert all(not held[k]["kind"] for k in ("FJ702-178", "FJ702-180", "FJTK-A09"))
    cards = FOLDER/"section-review"
    assert {p.stem for p in cards.glob("[AB]??.png")} == STATIONS.keys()
    for side, name in ORIGINALS.items():
        original = Image.open(FOLDER/name).convert("RGB")
        recorded = Image.open(cards/f"fig-3{side}.png").convert("RGB")
        for panel in (recorded, marked_panel(side)):
            same = panel.crop((0, 64, original.width, 64+original.height))
            assert original.tobytes() == same.tobytes()


def test_historical_alignment_and_datum():
    panels = maps()
    assert Counter(r["panel"] for r in panels) == {"yu": 96, "os": 67, "ho": 53}
    assert Counter(r["interpretation"] for r in panels if r["panel"] == "yu") == {
        "plotted thickness": 64, "no stated detection threshold": 11, "undefined plus qualifier": 5,
        "uncertain mark": 3, "screened out": 13}
    assert sum(r["interpretation"] == "whole Hōei, phase unavailable" for r in panels) == 44
    logs = layers()
    links = link_logs(logs, {r["key"]: r for r in panels})
    assert len(links) == 15
    assert [(links[k]["station"], links[k]["comparison_cm"]) for k in
            ("MY88-Y048", "MY88-Y055", "MY88-Y096", "MY88-O019")] == [(573, "94"), (356, "18"), (933, "17"), (683, "100")]
    assert bounds(1097, 1183) == (87, 98)
    with pytest.raises(ValueError, match="scale"):
        bounds(1097, 1101)
    for r in logs:
        if r["second_cm"] != "":
            assert r["low_cm"] <= r["second_cm"] <= r["high_cm"]
    controls = receipt()["checks"]
    recorded = {(r["panel"], r["check"], r["source_datum"]): r["residual_m"] for r in controls}
    for panel in FRAMES:
        for name in ("C036 summit", "C001 main crater"):
            assert recorded[panel, name, "Tokyo"] < 255 < 547 < recorded[panel, name, "WGS84"]
    assert len([r for r in controls if r["check"].startswith("shore")]) == 36
    assert recorded["index", "Suginasawa 573 / Loc. 115", "Tokyo"] == 415.3
    assert recorded["yu", "Suginasawa 94 cm / Loc. 115", "Tokyo"] == 395.3


def test_complete_history_without_pseudoreplication(ledgers):
    k, m, o = (ledgers[s] for s in CASES)
    for ledger, n in zip((k, m, o), (18, 7, 27)):
        historical = [r for key, r in ledger.items() if r["kind"] and key.startswith("MY88-")]
        assert len(historical) == n
        assert all(float(r["historical_nearest_m"]) > 800 for r in historical)
        assert all(r["alternate_longitude"] and r["alternate_latitude"] for r in historical)
        assert all(r["kind"] or r["decision"] for r in ledger.values())
    assert k["MY88-Y048"]["accepted_id"] == m["MY88-L573"]["accepted_id"] == "FJ702-115"
    assert [k["FJ702-115"][v] for v in ("source_value_cm", "superseded_kind", "superseded_cm", "value_cm")] == [
        "25.5", "lower_limit", "25.5", "94"]
    assert k["MY88-Y055"]["accepted_id"] == m["MY88-L356"]["accepted_id"] == "FJ732-62"
    assert k["MY88-Y096"]["historical_station"] == "933" and "MY88-L933" not in k
    assert m["MY88-L933"]["kind"] == "interval" and (m["MY88-L933"]["value_cm"], m["MY88-L933"]["upper_cm"]) == ("7", "17")
    assert m["MY88-L216"]["kind"] == "" and "MY88-L218" not in m
    assert all(r["reading"] == "attribution_uncertain" for r in (k["MY88-Y029"], m["MY88-L917"]))
    assert all(o[key]["reading"] == "unclear_thickness" for key in ("MY88-O017", "MY88-O019"))
    assert o["MY88-O091"]["value_cm"] == "10"
    assert all(not r["kind"] for r in k.values() if r["source_value_cm"].startswith("+") or r["source_value_cm"] == "0")


def test_independent_reprojection():
    """Second path through inverse Bessel AEQD and EPSG operation 15484."""
    from pyproj import Geod, Proj, Transformer

    distance = Geod(ellps="WGS84")
    datum = Transformer.from_pipeline("urn:ogc:def:coordinateOperation:EPSG::15484")
    maps_by_name = {panel: Proj(proj="aeqd", lon_0=f.longitude, lat_0=f.latitude, ellps="bessel")
                    for panel, f in FRAMES.items()}
    errors = []
    for slug in CASES:
        for r in read_csv(ROOT/"data/audits"/slug/"historical-positions.csv"):
            panel = r["panel"]
            east, north = FRAMES[panel].local(float(r["x_px"]), float(r["y_px"]))
            lon, lat = maps_by_name[panel](east, north, inverse=True)
            latitude, longitude = datum.transform(lat, lon)
            errors.append(distance.inv(longitude, latitude, float(r["longitude"]), float(r["latitude"]))[2])
    assert len(errors) == 160 and max(errors) < .7


def test_osawa_plates_and_unmatched_marks(source, ledgers):
    root = ROOT/"data/audits/fuji-osawa"
    s = ledgers["fuji-osawa"]
    comparisons = {m["id"]: m for m in read_csv(root/"map-checks.csv")}
    assert len(comparisons) == 145
    for summary in read_csv(root/"map-registration.csv"):
        marks = [m for k, m in comparisons.items() if k.startswith(summary["panel"])]
        ties = [m for m in marks if m["omitted_control_error_m"]]
        expected = (57, 38) if summary["panel"] == "YA14" else (88, 33)
        assert (len(marks), len(ties)) == expected
        assert all(t["control"] == "1" and t["paired_702_cm"] == t["label_cm"] for t in ties)
        assert max(float(t["omitted_control_error_m"]) for t in ties) < 270
        assert 1950 < float(summary["graphic_2km_m"]) < 2050
        if summary["panel"] == "YA14":
            assert float(summary["tokyo_error_m"]) < 60 < 400 < float(summary["modern_error_m"])
        else:
            assert float(summary["modern_error_m"]) < 40
            paired = {int(t["loc_702"]) for t in marks if t["loc_702"]}
            assert len(paired) == 85
            missing = {int(r["loc"]) for r in s.values() if r["thickness_702_cm"]} - paired
            assert missing == {52, 89, 168, 193, 194, 200}
    for key, value, earlier in [("YA20-O038", "72", "YA14-O011"), ("YA20-O082", "16", "YA14-O054")]:
        assert s[key]["value_cm"] == comparisons[key]["label_cm"] == comparisons[earlier]["label_cm"] == value
        assert comparisons[key]["other_mark"] == earlier and earlier not in s
        assert (s[key]["alternate_longitude"], s[key]["alternate_latitude"]) == (
            comparisons[earlier]["longitude"], comparisons[earlier]["latitude"])
        assert float(comparisons[key]["separation_m"]) < 26
    assert s["MY88-O038"]["value_cm"] == "65" and s["FJ702-088"]["value_cm"] == "18"
    assert all(s[k]["source_value_cm"] == "60" and not s[k]["kind"] for k in ("YA14-O015", "YA14-O019"))
    assert comparisons["YA20-O085"]["separation_m"] == "230.2"
    assert s["YA20-O085"]["source_value_cm"] == "0" and not s["YA20-O085"]["kind"]
    assert comparisons["YA20-O019"]["label_cm"] == source.survey[72]["AS"] == "9"
    assert not s["FJ702-069"]["thickness_702_cm"] and not s["YA20-O019"]["kind"]
    assert not s["YA20-O028"]["kind"] and not s["FJ702-055"]["kind"]
    assert s["FJ702-091"]["value_cm"] == "490"
    assert (comparisons["YA20-O050"]["label_cm"], comparisons["YA20-O053"]["label_cm"]) == ("92", "94")
    assert (s["FJ702-049"]["value_cm"], s["FJ702-040"]["value_cm"]) == ("94", "92")


def test_ohnuma_table_and_independent_graphical_envelopes(ledgers):
    k, m, _ = (ledgers[s] for s in CASES)
    profiles = readings()
    assert len(profiles) == 10 and len([r for r in profiles if r["first_cm"]]) == 9
    controls = coordinates()
    assert controls[361]["longitude"] == "138.95312" and controls[361]["latitude"] == "35.29626"
    assert all(35 < p["check_shift_m"] < 36 for p in controls.values())
    assert (k["MS86-361"]["value_cm"], m["MS86-361"]["value_cm"]) == ("17", "11")
    for ledger in (k, m):
        assert ledger["MS86-361"]["kind"] == "measurement"
        assert all(ledger[f"MS86-{i}"]["kind"] == "interval" for i in (951, 923, 927))
        assert ledger["MS86-923"]["nearest_other_fitted"] != "MS86-953"
    assert (k["MS86-923"]["value_cm"], k["MS86-923"]["upper_cm"]) == ("10.5", "13")
    assert (m["MS86-923"]["value_cm"], m["MS86-923"]["upper_cm"]) == ("11", "13.5")
    assert k["MS86-953"]["accepted_id"] == "MY88-Y081" and not k["MS86-953"]["kind"]
    assert not m["MS86-953"]["source_value_cm"] and not m["MS86-953"]["reading"]
    for r in profiles:
        if r["top_px"]:
            for estimate in ("first_cm", "second_cm"):
                assert float(r["low_cm"]) <= r[estimate] <= float(r["high_cm"])
    with pytest.raises(ValueError, match="Conflicting reads"):
        chart(dict(profiles[0], top_px=1800), ohnuma_source()["section"])


def test_road_sections_calibration_and_independent_height_checks(ledgers):
    k, m, _ = (ledgers[s] for s in CASES)
    estimates = {r["key"]: r for r in chart_readings()}
    inferred = estimates["KO98-77"]
    assert inferred["exposed_cm"] == pytest.approx(410/289*200)
    assert inferred["low_cm"] == pytest.approx(406/293*200)
    assert inferred["derived_limit_cm"] == 275
    assert (k["KO98-77"]["kind"], k["KO98-77"]["value_cm"]) == ("lower_limit", "275")
    assert (k["KO98-58"]["kind"], k["KO98-58"]["value_cm"]) == ("measurement", "130")
    assert k["KO98-58"]["nearest_other_fitted"] == "FJ702-147"
    assert estimates["KO98-67"]["text_cm"] == 20
    assert k["KO98-67"]["reading"] == m["KO98-67"]["reading"] == "attribution_uncertain"
    controls = json.loads(TERRAIN.read_bytes())
    assert controls["offset_grid"] == [5, 2]
    assert {p for p, row in controls["residuals"].items() if not row["fit_control"]} == {"58", "67", "77"}
    assert controls["which_58"][1]["tolerance_m"] == 20
    assert controls["which_58"][1]["min_distance_to_147_m"] > 145
    shore = read_csv(FOLDER/"history/context-map-checks.csv")
    assert max(float(r["distance_to_shore_m"]) for r in shore if r["source"] == "KO98") < 151


def test_contextual_sites_and_conflicting_dates(ledgers):
    k, m, o = (ledgers[s] for s in CASES)
    rows = read_csv(HOLDS)
    for r in rows:
        ledger = dict(Kng=k, Msd=m, Syk=o)[r["unit"]]
        item = ledger[r["id"]]
        assert not item["kind"]
        assert (item["longitude"], item["latitude"]) == context_position(r)
    assert k["IZ77-01"]["accepted_id"] == "MY88-Y050"
    assert k["JA96-KT23"]["reading"] == "occurrence_only" and not k["JA96-KT23"]["source_value_cm"]
    assert not k["JA96-KT27"]["longitude"]
    assert k["EN89-NZ"]["longitude"] == "139.92758" and k["EN89-NZ"]["latitude"] == "35.84986"
    assert not k["KY21-MF20-01"]["source_value_cm"] and k["FJ-IY26"]["source_value_cm"] == "73"
    assert k["FJ-SKGU4"]["source_value_cm"] == "37" and not k["FJ-SKGU4"]["longitude"]
    dates = read_csv(FOLDER/"history/chronology.csv")
    controls = {r["sample"]: r for r in dates if r["lab"].startswith("Beta-")}
    assert controls["FJM332"]["lab"] == "Beta-155448"
    assert controls["FJM330"]["lab"] == "Beta-163312" and controls["FJM330"]["age_14C_BP"] == "8600"
    assert controls["FJM324"]["horizon"] == "S-10"
    assert [(r["lab"], r["horizon"]) for r in dates if r["sample"] == "1204C-5"] == [
        ("Beta-163326", "S-22"), ("Beta-163327", "S-18")]
    assert {r["age_14C_BP"] for r in dates if r["lab"] == "GaK-6282"} == {"1910", "1250"}
