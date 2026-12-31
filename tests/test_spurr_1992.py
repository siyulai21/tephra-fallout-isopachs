"""Check the Crater Peak source edition independently of any fitted volume."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np
from PIL import Image
import pytest
from pyproj import Geod

from benchmarks import spurr_1992 as survey
from benchmarks import spurr_1992_geodesy as geo
from benchmarks.european_airfall import read_csv
from src.empirical_isopach.core.archive import load_inventory
from src.empirical_isopach.core.observations import read_observations


def keyed(rows, field="id"):
    result = {row[field]: row for row in rows}
    assert len(result) == len(rows)
    return result


def input_rows(figure):
    return keyed(read_csv(survey.filenames(figure)[0]), "EvidenceID")


def ledger(name):
    return read_csv(survey.AUDIT / f"{name}.csv")


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    scratch = tmp_path_factory.mktemp("spurr")
    files = survey.build(scratch)
    for path, contents in files.items():
        assert path.read_bytes() == contents, path
    return scratch


def test_complete_source_census(replay):
    manifest = keyed(read_csv(survey.SOURCE / "files.csv"), "file")
    for filename, digest in {
        "usgs-ofr-01-370.pdf": "4a24e1d2339d9c74a5aabf78fbafabae697d559fa5640deb9d5258d5e8613119",
        "us_noaa_alaska.tif": "9d29d595b66e2316411af73993fbb6cc298e2917ef3ca88ab2f80b22b147d653",
        "usgs-b2139-p082.png": "309f12910123cb3928dae59004f61945c8f9760d34697675bd71c8d80506935b",
    }.items():
        path = survey.SOURCE / filename
        if path.is_file():
            assert sha256(path.read_bytes()).hexdigest() == digest
        else:
            assert filename in survey.ARCHIVED_ORIGINALS
            assert manifest[filename]["sha256"] == digest
    samples = ledger("sample-checks")
    assert len(samples) == 156
    assert len({(s["pdf_page"], s["row"]) for s in samples}) == 156
    assert len({s["id"] for s in samples}) == 117
    assert Counter(s["table"] for s in samples) == {"1": 12, "3": 68, "5": 76}
    assert len(ledger("station-positions")) == 117
    for fig, month in geo.MONTH.items():
        edition = json.loads((survey.AUDIT / month / "provenance.json").read_text())
        report, fit = survey.filenames(fig)
        assert edition["fitting_sha256"] == sha256(fit.read_bytes()).hexdigest()
        assert edition["cases"]["principal"]["sha256"] == sha256(report.read_bytes()).hexdigest()
        assert report.read_bytes() == fit.read_bytes()
        accepted = input_rows(fig)
        sites, _ = load_inventory(fit, supplied=survey.AUDIT / month / "archive-sites.json")
        held = keyed(sites["sites"])
        assert not accepted.keys() & held.keys()
        all_ids = keyed(ledger(month + "/localities"))
        assert set(all_ids) == accepted.keys() | held.keys()
        assert len(all_ids) == geo.COUNT[fig] + 2 * int(fig == 8)
        assert edition["additional_places"] == (["CP92-J-FL", "CP92-J-MHS"] if fig == 8 else [])
        assert all(r["decision"] and r["survey"] for r in all_ids.values())
        assert (replay / month / "principal-fitting.csv").read_bytes() == fit.read_bytes()
        data, meta = read_observations(fit)
        n, intervals, upper = {8: (12, 3, 2), 11: (24, 9, 1), 16: (32, 11, 5)}[fig]
        assert len(data.xy) == len(accepted) == len({(r["Lon"], r["Lat"]) for r in accepted.values()}) == n
        assert (meta["n_intervals"], meta["n_upper_limits"]) == (intervals, upper)
        assert not data.reported_minimum.any()
        assert np.isfinite(data.log_value).all()


def test_june_distances_swap_and_corn_snow():
    lines = keyed(ledger("station-positions"))
    items = input_rows(8)
    a, b = lines["CP92-J-02"], lines["CP92-J-03"]
    assert (a["position_row"], b["position_row"]) == ("3", "2")
    assert a["adopt_lon_nad27"] == b["literal_lon_nad27"]
    assert a["adopt_lat_nad27"] == b["literal_lat_nad27"]
    assert float(a["row_change_m"]) == pytest.approx(6413, abs=1)
    assert 12 < float(a["vent_range_km"]) < 13
    assert 17 < float(b["vent_range_km"]) < 18
    assert 63 < float(lines["CP92-J-08"]["vent_range_km"]) < 64
    assert [r["id"] for r in lines.values() if r["printed_station"] != r["position_row"]] == [a["id"], b["id"]]
    assert items[a["id"]]["Thickness"] == "8"
    assert (items[b["id"]]["Lower_cm"], items[b["id"]]["Upper_cm"]) == ("3.5", "4")
    assert [items[f"CP92-J-{n:02d}"]["Limit_cm"] for n in (9, 10)] == ["0.7", "0.4"]
    assert items["CP92-J-FL"]["Thickness"] == "0.3"
    assert "199205-313040" in items["CP92-J-FL"]["Reference"]
    candidates = [r for r in ledger("place-checks") if r["name"] == "Finger Lake"]
    assert len(candidates) == 4
    northern, = [r for r in candidates if float(r["bearing_deg"]) < 45]
    assert northern["gnis"] == "1402052"
    assert float(northern["june_km"]) > 20
    manley = items["CP92-J-MHS"]
    assert (manley["Lower_cm"], manley["Upper_cm"]) == ("0.1", "0.2")
    assert "Denali National Park and Manley Hot Springs" in manley["Reference"]
    assert "CP92-J-DNP" not in items
    places = keyed(ledger("place-checks"), "gnis")
    assert float(places["1405922"]["vent_range_km"]) == pytest.approx(424.1, abs=.1)
    assert float(places["1405922"]["june_km"]) > 250
    for gnis in ("1404435", "1412242"):
        assert 255 < float(places[gnis]["vent_range_km"]) < 265
    assert float(places["1423625"]["vent_range_km"]) > 320


def test_vent_and_nad27_transform_have_independent_checks():
    info = geo.vent_audit()
    assert info["source_strokes_px"]["cross_X"]["center"] == 1244.5
    assert info["source_strokes_px"]["cross_Y"]["center"] == 1254
    assert 15 < info["scale_only_gap_m"] < 25
    assert abs(info["bar_px_per_km"] - info["miles_bar_px_per_km"]) < 1
    source = info["cross_lonlat_nad27"]
    # Rounded independent description of the chart reading.
    approx = (-152-14/60-29/3600, 61+16/60)
    assert Geod(ellps="clrk66").inv(*source, *approx)[2] < 35
    assert 125 < info["datum_shift_m"] < 140
    assert geo.distance(info["accepted_lonlat"], geo.gazetteer()["1414051"][1]) > 3500
    rows = ledger("station-positions")
    assert all(90 < float(r["datum_shift_m"]) < 145 for r in rows)
    assert all(float(r["three_parameter_gap_m"]) < 21 for r in rows)
    assert max(float(r["round_trip_mm"]) for r in rows) < .01
    assert sum(float(r["dms_roundoff_m"]) > 900 for r in rows) == 4
    carried = keyed(rows)["CP92-A-23"]
    assert float(carried["literal_lon_nad27"]) == pytest.approx(-150.6)
    controls = keyed(ledger("seismic-controls"), "station")
    assert float(controls["CRP"]["register_if_nad27_gap_m"]) < 10
    assert float(controls["CRP"]["register_raw_gap_m"]) > 130
    assert float(controls["CP2"]["register_if_nad27_gap_m"]) > 150


def test_the_plates_do_not_create_duplicate_sites():
    markers = ledger("plate-registration")
    assert len(markers) == 119
    assert {k: v for k, v in Counter(r["id"] for r in markers).items() if v != 1} == {
        "CP92-S-09": 2, "CP92-S-10": 2}
    for f in {r["detail"] for r in markers}:
        with Image.open(survey.AUDIT / "plates" / f) as image:
            assert min(image.size) > 440
    june = keyed([r for r in markers if r["id"].startswith("CP92-J-")])
    for n in ("02", "03"):
        r = june["CP92-J-"+n]
        assert r["controls"] == "8"
        assert float(r["adopted_error_m"]) < 500 < 6000 < float(r["literal_error_m"])
    for n in ("05", "06"):
        r = june["CP92-J-"+n]
        assert r["nearest_adopted"] == r["id"]
    anomalies = {r["id"] for r in markers if r["panel"] != "locator" and
                 float(r["adopted_error_m"]) > .75*float(r["mark_diameter_m"])}
    assert {"CP92-S-03", "CP92-S-51", "CP92-S-53", "CP92-S-54", "CP92-A-47"} <= anomalies
    s3 = keyed(ledger("neighbours"))["CP92-S-03"]
    assert (s3["august_id"], s3["august_km"]) == ("CP92-A-11", "0.054")
    assert input_rows(11)["CP92-A-11"]["Thickness"] == "3.8"
    assert input_rows(16)["CP92-S-03"]["Lower_cm"] == "5"
    table, plot = [r for r in ledger("terrain") if r["id"] == "CP92-S-03"]
    assert table["field_ft"] == "4100"
    assert float(table["tyonek_px"]) > 2500 > 2100 > float(plot["tyonek_px"])
    for r in (table, plot):
        assert int(r["min_100m_ft"]) < 4100 < int(r["max_100m_ft"])


def test_no_pseudodepths_and_replicates():
    checks = ledger("sample-checks")
    tab = {(r["id"], r["sample"]): r for r in checks}
    assert tab["CP92-A-08", "1"]["implied_min_kg_m3"] == "38.40"
    assert [tab["CP92-A-22", str(i)]["implied_min_kg_m3"] for i in [1, 2]] == ["2800.00", "2728.00"]
    assert tab["CP92-S-06", "1"]["implied_min_kg_m3"] == "4810.00"
    assert tab["CP92-S-49", "1"]["implied_min_kg_m3"] == "3210.00"
    assert tab["CP92-S-49", "2"]["implied_min_kg_m3"] == ""
    assert float(tab["CP92-A-48", "2"]["printed_minus_calculated_g_m2"]) > .65
    aug, sep = input_rows(11), input_rows(16)
    assert all(geo.key(f, n) not in (aug if f == 11 else sep) for f, n in survey.WITHHOLD)
    assert all(r["disposition"] == "no numerical depth" or r["station_decision"] == "unclear_thickness"
               for r in checks if not r["accepted_id"])
    assert (aug["CP92-A-13"]["Lower_cm"], aug["CP92-A-13"]["Upper_cm"]) == ("0.2", "0.8")
    assert aug["CP92-A-30"]["Thickness"] == "0.1"
    assert aug["CP92-A-47"]["Upper_cm"] == "0.3"
    assert (sep["CP92-S-51"]["Lower_cm"], sep["CP92-S-51"]["Upper_cm"]) == ("0.1", "0.3")
    assert not {"CP92-A-38", "CP92-A-39", "CP92-A-42", "CP92-A-45", "CP92-A-46"} & aug.keys()
    assert not {"CP92-S-02", "CP92-S-04", "CP92-S-55"} & sep.keys()
    for v in ("0", "light", "NM", "no ash", "", "trace"):
        assert survey.depth(v) is None
    for value in ("0.0", "1-1", "2-1", "-4", "0-1", "thin", "<1-2"):
        with pytest.raises(ValueError):
            survey.depth(value)


def test_sensitivity_signatures(replay):
    for month, count in (("june", 14), ("august", 12), ("september", 13)):
        rows = ledger(month + "/sensitivity")
        assert len(rows) == len({r["fitting_sha256"] for r in rows}) == count
        for r in rows:
            p = replay / month / (r["scenario"]+"-fitting.csv")
            assert sha256(p.read_bytes()).hexdigest() == r["fitting_sha256"]
            data, _ = read_observations(p)
            assert len(data.xy) == int(r["n"])
    def trial(month, name):
        return keyed(read_csv(replay / month / (name+"-fitting.csv")), "EvidenceID")
    assert trial("june", "literal-join")["CP92-J-02"]["Lon"] == input_rows(8)["CP92-J-03"]["Lon"]
    assert trial("june", "late-ranges")["CP92-J-10"]["Lower_cm"] == "0.3"
    old = (replay / "june/without-manley-fitting.csv").read_bytes()
    assert sha256(old).hexdigest() == "d2989c63883728ea8ca46456cfda1200d1be8da9afad55a427bd759130371814"
    assert trial("june", "manley-upper")["CP92-J-MHS"]["Limit_cm"] == "0.2"
    assert len(trial("june", "without-communities")) == 10
    assert len(trial("june", "july-only")) == 8
    for name, gnis in [("denali-lake", "1412242"), ("denali-kantishna", "1404435")]:
        alt = trial("june", name)
        assert alt.keys() - input_rows(8).keys() == {"CP92-J-DNP"}
        assert gnis in alt["CP92-J-DNP"]["Reference"]
        assert alt["CP92-J-DNP"]["Lon"] != alt["CP92-J-MHS"]["Lon"]
    assert len(trial("august", "literal-depths")) == 27
    assert len(trial("september", "literal-depths")) == 34
    assert trial("september", "northwest-map")["CP92-S-54"]["Limit_cm"] == "0.05"


def test_split_preflight_and_fixed_masks():
    from benchmarks import spurr_1992_design as design
    for path, content in design.build().items():
        assert path.read_bytes() == content, path
    by_month = keyed(ledger("design/geometry"), "month")
    assert [x["historical"] for x in by_month.values()] == ["infeasible"]*3
    assert [x["exploratory_plan"] for x in by_month.values()] == [
        "leave_location_out", "outer_measured", "outer_measured"]
    assert all(float(x["largest_gap_deg"]) > 300 for x in by_month.values())
    settings = {(r["month"], r["fraction"]): r for r in ledger("design/eligibility")}
    assert settings["august", "1"]["outer_measured"] == settings["september", "1"]["outer_measured"] == "1"
    assert settings["june", "0.5"]["outer_measured"] == "0"
    assert settings["june", "0.5"]["outer_finite"] == "1"
    assert settings["june", "0.5"]["leave_location_out"] == "0"
    assert settings["june", "0.25"]["leave_location_out"] == "1"
    assert settings["september", "1"]["quadrants_nonempty"] == "0"
    assert all(r["historical_nested"] == "0" for r in settings.values())
    ids = {m: set(input_rows(f)) for f, m in geo.MONTH.items()}
    masks = ledger("design/masks")
    for r in masks:
        a, b, c = (set(r[key].split()) for key in ("train", "test", "excluded"))
        assert not (a & b or a & c or b & c)
        assert len(a) == int(r["all_n"]) and len(b) == int(r["test_n"])
        assert int(r["measured_n"]) <= int(r["finite_n"]) <= len(a)
        if r["status"] == "populated":
            assert float(r["nearest_km"]) > float(r["buffer_km"])
        if r["status"] != "empty test" and r["design"] != "inner":
            assert a | b | c == ids[r["month"]]
    for month, row in by_month.items():
        name = "location" if month == "june" else "geographic"
        kept = [m for m in masks if m["month"] == month and m["design"] == name
                and m["buffer_km"] == row["exploratory_buffer_km"]]
        assert len(kept) == (12 if month == "june" else 4)
        assert all(m["measured_eligible"] == "1" for m in kept)
        assert Counter(id_ for m in kept for id_ in m["test"].split()) == Counter(ids[month])


def test_auxiliary_folds_and_geographic_overlap():
    overlap = ledger("design/overlap")
    assert len(overlap) == 3 * 5 * 4
    copies = [r for r in overlap if r["identical_masks"] == "1"]
    assert [(r["month"], r["auxiliary"], r["geographic_fold"]) for r in copies] == [
        ("june", "distal", "3"), ("august", "distal", "3")]
    for r in overlap:
        assert int(r["n_shared"]) == len(r["shared"].split())
        if r["month"] == "september":
            if r["auxiliary"] == "quadrants":
                assert r["auxiliary_status"] in {"empty test", "empty training"}
            elif r["geographic_fold"] == "3":
                assert (r["n_shared"], r["geo_n"], r["auxiliary_n"]) == ("7", "8", "8")
    june = [r for r in ledger("design/masks") if r["month"] == "june"
            and r["fraction"] == "0.5" and r["design"] == "geographic"]
    assert [int(r["measured_n"]) for r in june] == [5, 4, 5, 7]
    assert [int(r["finite_n"]) for r in june] == [7, 7, 7, 9]
    assert all(r["measured_rank"] == "2" and int(r["measured_distinct"]) >= 4 for r in june)
    assert (june[3]["test_measured"], june[3]["test_intervals"]) == ("0", "1")


def test_geometry_does_not_read_depth_magnitudes():
    from dataclasses import replace
    from benchmarks import spurr_1992_design as design

    for fig, month in geo.MONTH.items():
        path = survey.filenames(fig)[1]
        data, meta = read_observations(path)
        # Pass only the location and stable ID from the station table. Move
        # every log depth and threshold while preserving width and event type.
        coordinates = [{k: row[k] for k in ("EvidenceID", "Lon", "Lat")} for row in read_csv(path)]
        before = design.diagnose(month, data, meta, coordinates)
        movement = np.linspace(-4, 4, len(coordinates))
        after = design.diagnose(month, replace(data, log_value=data.log_value+movement,
                                             interval_log_upper=data.interval_log_upper+movement),
                                meta, coordinates)
        assert before == after


def test_independent_fallback_counts():
    from benchmarks import spurr_1992_support as independent
    for path, content in independent.build().items():
        assert path.read_bytes() == content
    rows = ledger("design/support")
    assert len(rows) == 408
    assert sum(r["counting"] == "all" for r in rows) == 156

    def eligible(month, kind, fraction, counts="all"):
        sel = [r for r in rows if r["month"] == month and r["design"] == kind
               and r["fraction"] == fraction and r["counting"] == counts]
        return tuple(sum(int(r[k]) for r in sel) for k in ("strict", "mixed", "mixed_le_1p5"))

    assert eligible("june", "geographic", "0.5") == (1, 4, 4)
    assert eligible("june", "geographic", "0.5", "no_manley") == (1, 4, 4)
    assert eligible("june", "geographic", "0.5", "no_finger") == (1, 3, 2)
    assert eligible("june", "geographic", "0.5", "no_communities") == (1, 2, 2)
    assert eligible("june", "location", "0.25", "no_communities") == (6, 12, 12)
    assert eligible("june", "quadrants", "0.5") == (0, 1, 0)
    assert eligible("august", "quadrants", "1") == (0, 2, 1)
    assert eligible("september", "quadrants", "1") == (0, 0, 0)
    for month in ("august", "september"):
        assert eligible(month, "geographic", "1") == (4, 4, 4)


def test_width_diagnostic_against_likelihood_differences():
    from benchmarks import spurr_1992_support as independent
    from scipy.special import ndtr

    widths = ledger("design/widths")
    assert len(widths) == 23
    for source in widths:
        w = float(source["log_width"])
        s = .25
        def ll(mu):
            return np.log(ndtr((w/2-mu)/s) - ndtr((-w/2-mu)/s))
        distance = 0.0001
        numeric = -(ll(distance) + ll(-distance) - 2*ll(0)) * (s/distance)**2
        assert independent.curvature(w, s) == pytest.approx(numeric, abs=1e-7)
        assert float(source["curvature_s0.25"]) == pytest.approx(numeric, abs=1e-6)
    assert not independent.measured({"Kind": "measurement", "Reported_lower_limit_cm": "4"})
    assert independent.interval({"Kind": "upper_limit"}) is None
    with pytest.raises(ValueError):
        independent.interval({"Kind": "interval", "Lower_cm": ".5", "Upper_cm": ".4"})


def test_all_episodes_project_once_per_physical_section():
    from src.empirical_isopach.core.catalog import dataset_record

    path = survey.INPUT / "spurr-1992-sequence-fitting.csv"
    rec = dataset_record(path)
    root = survey.INPUT.parent
    phases = keyed(read_csv(root / rec["phases_file"]), "EvidenceID")
    reported = keyed(read_csv(root / rec["reported_file"]), "EvidenceID")
    fitting = keyed(read_csv(path), "EvidenceID")
    held = keyed(load_inventory(path)[0]["sites"])
    assert list(fitting) == list(reported)
    assert len({p["SectionID"] for p in phases.values()}) == len(phases) == 73
    assert len(held) == 59 and held.keys().isdisjoint(reported)
    assert len(held.keys() | reported.keys()) == 117 + 4 + 1 + 2
    assert len({(r["Lon"], r["Lat"]) for r in reported.values()}) == 65
    assert Counter(phases[i]["Phases"] for i in reported) == {
        "Jun": 10, "Aug": 24, "Sep": 30, "undifferentiated": 1,
    }
    assert phases["CP92-A-11"]["SectionID"] != phases["CP92-S-03"]["SectionID"]
    assert "CP92-G-J" not in phases and "CP92-J-02" in phases
    assert phases["CP92-G-A"]["Thickness"] == "15"
    sep = phases["CP92-G-S"]
    assert (sep["Kind"], sep["Lower_cm"], sep["Upper_cm"]) == ("interval", "17", "19")
    for key, floor in (("CP92-G-A", "15"), ("CP92-G-S", "17")):
        assert phases[key]["SectionCompleteness"] == "partial"
        assert reported[key]["Limit_cm"] == fitting[key]["Reported_lower_limit_cm"] == floor
    assert phases["CP92-CP5"]["PhaseAttribution"] == "unknown"
    assert reported["CP92-CP5"]["Limit_cm"] == "5"
    assert reported["CP92-A-13"]["Limit_cm"] == "0.2"
    assert len(phases.keys() & held.keys()) == 8
    logs = {r["EvidenceID"]: r for r in read_csv(survey.AUDIT / "coop.csv") if r["EvidenceID"]}
    for key, value in (("CP92-J-FL", "0.3175"), ("CP92-J-MHS", "0.079375"),
                       ("CP92-S-COOP-509861", "0.635"), ("CP92-S-COOP-508945", "0.3175")):
        assert all(logs[key][k] == v for k, v in phases[key].items())
        assert reported[key]["Limit_cm"] == fitting[key]["Thickness"] == value
        assert fitting[key]["Reported_lower_limit_cm"] == value
    assert phases["CP92-S-COOP-508945"]["Upper_cm"] == "0.635"
    for fig, month in ((8, "Jun"), (11, "Aug"), (16, "Sep")):
        for source in read_csv(survey.filenames(fig)[0]):
            key = source["EvidenceID"]
            phase = phases[key]
            assert phase["Phases"] == month and phase["SequenceScope"] == "single_phase"
            if key in {"CP92-J-FL", "CP92-J-MHS"}:
                assert all(phase[k] == logs[key][k] for k in source)
                assert phase["Phases"] == "Jun"
                continue
            assert all(phase[k] == v for k, v in source.items())
            if source["Kind"] == "upper_limit":
                assert key in held and key not in fitting
                continue
            minimum = source["Thickness"] or source["Lower_cm"]
            assert reported[key]["Kind"] == "lower_limit"
            assert reported[key]["Limit_cm"] == fitting[key]["Thickness"] == minimum
            assert fitting[key]["Reported_lower_limit_cm"] == minimum
            assert (fitting[key]["Lon"], fitting[key]["Lat"]) == (phase["Lon"], phase["Lat"])
