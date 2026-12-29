"""Source, digitization, overlap and fitting checks for the Mount St. Helens reinspection."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np
from PIL import Image
import pytest

from benchmarks import helens_reinspection as h
from benchmarks import helens_reinspection_layers as layers
from benchmarks import helens_volume_check as volume
from benchmarks.european_airfall import read_csv
from benchmarks.source_fixtures import plate_link


def ledger(name):
    return read_csv(h.AUDIT / f"{name}.csv")


def test_offline_replay_and_preceding_edition():
    files = h.build()
    for path, expected in files.items():
        assert path.read_bytes() == expected, path
    receipt = json.loads(files[h.AUDIT / "provenance.json"])
    assert receipt["parent_station_sha256"] == h.original.FIELD_HASH
    assert receipt["marks_by_figure"] == {"244": 212, "261": 170, "355": 179}
    assert (receipt["rows_reviewed"], receipt["rows_fitted"], receipt["archive_records"]) == (294, 206, 7)
    assert receipt["reported_events"] == {"measurement": 180, "lower_limit": 20, "interval": 6}
    assert receipt["source_sha256"] == {
        p.name: sha256(p.read_bytes()).hexdigest() for p in h.SOURCE.iterdir() if p.is_file() and p.suffix != ".md"
    }
    previous = h.INPUT.parent / "replay" / f"{h.original.STEM}-reported.csv"
    assert sha256(previous.read_bytes()).hexdigest() == h.PREVIOUS_SHA256
    assert read_csv(h.REPORTED)[:180] == read_csv(previous)
    assert receipt["fitting_sha256"] == sha256(files[h.FITTING]).hexdigest()
    assert receipt["cases"]["principal"]["sha256"] == sha256(files[h.REPORTED]).hexdigest()


def test_contacts_and_fitting_qualifiers():
    sites = h.indexed(ledger("columns"), "section")
    reported = h.indexed(read_csv(h.REPORTED), "EvidenceID")
    effective = h.indexed(read_csv(h.FITTING), "EvidenceID")
    assert reported.keys() == effective.keys()
    assert Counter(r["status"] for r in sites.values()) == {
        "component": 19, "paper_minimum": 1, "graphical": 6,
        "overlap": 17, "position": 13, "unresolved": 3,
    }
    assert {k for k, r in sites.items() if not r["centre_cm"]} == {"247-1", "259-B1", "259-C1"}
    assert sites["359-B6"]["value_cm"] == "1.7"
    assert sites["359-B6"]["status"] == "paper_minimum"
    assert sites["359-A1"]["reading_min_cm"] == "17.7"
    assert sites["359-A1"]["reading_max_cm"] == "18.0"
    assert {r["section"] for r in sites.values() if r["kind"] == "interval"} == {
        "359-A1", "359-A3", "359-B5", "359-C1", "359-C2", "359-C7",
    }
    assert not any(s["accepted_id"] for k, s in sites.items() if k.startswith("259-D"))
    for key, col in sites.items():
        site = f"MSH-USGS-{key}"
        if col["status"] != "unresolved":
            for field in ("raw_centre_cm", "independent_cm"):
                assert 0 < float(col["reading_min_cm"]) <= float(col[field]) <= float(col["reading_max_cm"])
        if col["status"] not in h.ACCEPTED:
            assert not col["kind"] and site not in reported
            continue
        raw, fit = reported[site], effective[site]
        assert col["marks"] == col["nearest_mark"]
        assert (raw["Lon"], raw["Lat"]) == (col["first_mark_lon"], col["first_mark_lat"])
        assert not raw["Thickness"]
        if col["status"] == "graphical":
            assert raw["Kind"] == fit["Kind"] == "interval"
            assert raw["Lower_cm"] == fit["Lower_cm"] == col["reading_min_cm"]
            assert raw["Upper_cm"] == fit["Upper_cm"] == col["reading_max_cm"]
            assert not fit["Reported_lower_limit_cm"]
        else:
            assert raw["Kind"] == "lower_limit" and fit["Kind"] == "measurement"
            assert raw["Limit_cm"] == fit["Thickness"] == fit["Reported_lower_limit_cm"]
            if col["status"] == "component":
                assert raw["Limit_cm"] == col["reading_min_cm"]


def test_graphical_bracket_covers_scale_and_both_readers():
    # Deliberately widen the top by one row at the second reading.
    contact = dict(top_first_px="12", top_last_px="13", base_first_px="63", base_last_px="65")
    scale = dict(top_first_px="5", top_last_px="7", base_first_px="105", base_last_px="107",
                 top_cm="10", base_cm="0", top_y_px="6", base_y_px="106")
    second = dict(top_y_px="11", base_y_px="65")
    result = h.calibrated_reading(contact, second, scale)
    assert (result["low_px"], result["high_px"]) == (49, 55)
    # Outward rounding of 490/103 and 550/97 at 1 mm.
    assert (result["reading_min_cm"], result["reading_max_cm"]) == ("4.7", "5.7")
    with pytest.raises(ValueError, match="Readers disagree"):
        h.calibrated_reading(contact, dict(second, top_y_px="9"), scale)
    with pytest.raises(ValueError, match="Invalid contact order"):
        h.ink_span(dict(contact, base_first_px="12"))


def test_registration_and_repeated_observation_screen():
    controls = ledger("control-residuals")
    for panel, maximum in [(244, 30), (261, 85), (355, 170)]:
        rows = [r for r in controls if int(r["map"]) == panel]
        assert sum(r["role"] == "fit" for r in rows) == 7
        assert all(float(r["axis_error_m"]) < .01 for r in rows if r["role"] == "fit")
        assert 0 < max(float(r["axis_error_m"]) for r in rows if r["role"] == "check") < maximum
    assert float(h.indexed(ledger("profile-checks"), "profile")["259-D"]["difference_pct"]) < -12
    rows = ledger("site-overlaps")
    assert len(rows) == 26 * 5
    assert all(float(r["segment_clearance_m"]) > 0 for r in rows)
    possible = [r for r in rows if float(r["disk_clearance_m"]) <= 0]
    assert [(r["id"], r["comparison"], r["possible_disk_overlap"]) for r in possible] == [
        ("MSH-USGS-359-C7", "Cutler-2015", "GP18")]
    assignment = ledger("waitt-comparison")
    assert len({r["assigned"] for r in assignment}) == len(assignment) == 22
    assert "M355-028" not in {r["assigned"] for r in assignment}
    assert min(float(r["extra_total_m_if_c7"]) for r in assignment) > 1600


def test_surveys_are_location_checks_only():
    samples = h.indexed(ledger("aliquot-comparison"), "sample")
    assert samples["RBW80-41"]["original_gap_m"] == "0.0"
    assert 375 < float(samples["RBW80-40"]["original_gap_m"]) < 377
    for sample, mark in [("RBW80-42", "M355-007"), ("RBW80-43", "M355-009")]:
        assert samples[sample]["nearest_symbol"] == mark
        assert samples[sample]["compatible_with_symbol"] == "True"
    wood = h.indexed(ledger("wood-comparison"), "id")
    assert len(wood) == 18
    assert wood["MSH-SW328"]["source_mm"] == "1" and wood["MSH-SW344"]["source_mm"] == "4"
    for key in ("MSH-SW282", "MSH-SW328", "MSH-SW344"):
        assert float(wood[key]["suffix_m"]) > 16000
        assert float(wood[key]["nearest_m"]) < 1100
    assert all(not r["id"].startswith("MSH-USGS-") or r["source_class"].startswith("PP1250-")
               for r in ledger("localities"))


def test_illustrated_totals_rechecked_from_both_ends():
    checks = ledger("profile-ends")
    assert len(checks) == 20
    direct = [c for c in checks if c["status"] == "graphical"]
    assert len(direct) == 6
    assert all(c["start_nearest"] == c["end_nearest"] == c["normalised_nearest"] for c in direct)
    assert {c["section"] for c in checks if c["start_nearest"] != c["end_nearest"]} == {"359-C4", "359-C6"}
    assert all(float(c["start_gap_m"]) < float(c["start_second_gap_m"]) for c in checks)
    assert all(float(c["end_gap_m"]) < float(c["end_second_gap_m"]) for c in checks)


def test_ritzville_field_provenance_and_overlap():
    rows = ledger("ritzville-external")
    assert [r["observed_mm"] for r in rows] == ["40", "30", "20", "11", "7", "<0.1"]
    assert [r["kind"] for r in rows] == 5 * ["measurement"] + ["upper_limit"]
    assert rows[-1]["value_cm"] == "0.01" and float(rows[-1]["nearest_m"]) > 37000
    assert [r["inside_screen"] for r in rows if r["inside_screen"]] == ["MSH-JD10", "MSH-JD9"]
    geometry = json.loads((h.AUDIT / "ritzville-registration.json").read_text())
    assert 39.8 < geometry["measured_scale_km"] < 40
    assert 87 < geometry["endpoint_distance_km"] < 89
    assert geometry["stated_transect_km"] == 75
    checks = ledger("ritzville-registration")
    assert max(float(r["error_m"]) for r in checks if r["role"] == "check") < 1300.
    assert max(float(r["left_out_error_m"]) for r in checks if r["role"] == "fit") < 600.
    assert max(float(r["max_omission_shift_m"]) for r in rows) < 400.
    # A second sampling, ineligible for the principal fit and all scenarios.
    assert not {tuple(r[k] for k in ("longitude", "latitude")) for r in rows} & {
        tuple(r[k] for k in ("Lon", "Lat")) for r in read_csv(h.FITTING)}


def test_inverse_projection_stencil_cancels_curvature():
    from benchmarks.helens_ritzville import derivative_stencil

    for step in (4., 16., 64.):
        delta, weight = derivative_stencil(step)
        x = delta / delta[-1]
        # Reproduce an affine derivative in the presence of nonzero
        # constant, quadratic, cubic and quartic terms.
        def f(x):
            return 2. + 0.7*x - 3*x**2 + 0.8*x**3 + 1.2*x**4
        assert (weight @ (f(x)-f(-x))) * delta[-1] == pytest.approx(.7, abs=2.e-14)
    with pytest.raises(ValueError, match="spacing"):
        derivative_stencil(np.nan)


def test_registration_stability_across_stencils_and_control_orders():
    from benchmarks import helens_ritzville as r

    fit = [x for x in read_csv(h.SOURCE / "ritzville-controls.csv") if x["role"] == "fit"]
    for i in range(len(fit) + 1):
        controls = [row for j, row in enumerate(fit) if i != j]
        base = r.solve(controls)
        for step in (4., 64.):
            alternate = r.solve(controls[::-1], step)
            for site in read_csv(h.SOURCE / "ritzville-sites.csv"):
                a = r.locate(base, *r.xy(site))
                b = r.locate(alternate, *r.xy(site))
                assert r.gap(a, b) < 0.0001
    with pytest.raises(ArithmeticError, match="underdetermined"):
        r.solve(fit[:3])

    # Exact signed control ticks still agree with independent floating-point fits.
    models, rows = h.register()
    for panel, beta in models.items():
        for i, axis in enumerate(("longitude", "latitude")):
            selected = [x for x in rows if int(x["map"]) == panel and x["axis"] == axis and x["role"] == "fit"]
            design = np.array([[1., x, y, x*y] for x, y in map(h.xy, selected)])[:, :len(selected)]
            ticks = np.array([float(x["arcminutes"]) for x in selected])
            np.testing.assert_allclose(design @ beta[i, :len(selected)], ticks, atol=2.e-11, rtol=0.)
            assert np.array_equal(h.solve_ticks(design[::-1], ticks[::-1]), beta[i, :len(selected)])
    with pytest.raises(ValueError, match="Singular"):
        h.solve_ticks(np.ones((3, 3)), [1., 2., 3.])


def test_superlevel_keeps_full_thickness_and_detached_annuli():
    # A log-linear profile in natural logs. Above 1 cm on [0,1] and [3,4].
    knots = np.asarray([0., 2., 4.])
    values = np.broadcast_to(np.asarray([1., -1., 1.])[:, None], (3, 8)) / np.log(10)
    grid = volume.PolarField(knots, values, 1.)
    result = volume.superlevel(grid, 1., 8)
    assert result["area_km2"] == pytest.approx(np.pi * (1+16-9))
    # Integrate r exp(1−r) over [0,1] and r exp(r−3) over [3,4].
    assert result["volume_km3"] == pytest.approx(2*np.pi*1e-5*(4*np.e-4))
    assert volume.within_radius(grid, 1.) == pytest.approx(2*np.pi*1e-5*(np.e-2))
    assert volume.superlevel(grid, 3., 4) == {"area_km2": 0., "volume_km3": 0.}
    flat = volume.PolarField(knots, np.zeros_like(values), 1.)
    assert volume.superlevel(flat, 1., 4)["volume_km3"] == pytest.approx(16*np.pi*1e-5)


def test_phase_map_registration_and_disk_counting():
    checks = [r for r in ledger("phase-registration") if r["role"] == "check"]
    assert len(checks) == 12 * 5 and max(float(r["error_px"]) for r in checks) < 2
    offsets = ledger("phase-offsets")
    assert len(offsets) == 6 * 5
    assert len(ledger("phase-ink")) == 179 * 6
    assert all(r["x_shift_px"] == r["y_shift_px"] == "0" for r in offsets if r["figure"] == "355")
    for r in offsets:
        if r["figure"] == "356":
            assert int(r["x_shift_px"]) in (44, 45)
            assert -7 <= int(r["y_shift_px"]) <= -5
            assert float(r["shifted_fraction"]) > float(r["original_fraction"]) + .3
    # Independent direct disk count at an off-center displacement.
    mask = np.random.default_rng(1980).random((181, 181)) < .25
    counts = layers.neighborhood(mask, np.array([[86, 91]]))[0]
    y, x = np.indices(mask.shape)
    disk = (x-86-30)**2 + (y-91+12)**2 <= layers.RADIUS**2
    assert disk.sum() == layers.AREA == 121
    assert counts[layers.RANGE-12, layers.RANGE+30] == np.sum(mask[disk])


def test_frozen_sensitivity_inputs():
    rows = h.indexed(ledger("scenario-inputs"), "scenario")
    threshold, sites, variants = h.sensitivity()
    assert threshold == 1 and sites[-1] == "MSH-TBUNKNOWN"
    assert list(rows) == ["principal", *variants]
    assert rows["without-PP1250"]["input_sha256"] == rows["without-PP1250"]["reported_sha256"] == h.PREVIOUS_SHA256
    assert rows["principal"]["input_sha256"] == sha256(h.FITTING.read_bytes()).hexdigest()
    assert rows["principal"]["reported_sha256"] == sha256(h.REPORTED.read_bytes()).hexdigest()
    assert rows["without-component-minima"]["observations"] == "186"
    assert rows["graphical-centres"]["changed"] == "25"
    assert rows["profile-positions"]["changed"] == "12"
    for _, edits in variants.values():
        assert "MSH-USGS-359-B6" not in edits
    assert len(variants["without-Wood"][0]) == 15


def test_station_cards_and_numbered_overlays():
    plates = h.indexed(ledger("plate-index"), "id")
    assert len(plates) == 620
    guide = (h.AUDIT / "VISUAL-CHECK.md").read_text()
    receipts = h.indexed(ledger("figure-hashes"), "filename")
    assert plates.keys() == {r["mark"] for r in ledger("map-marks")} | {r["section"] for r in ledger("columns")}
    for name, row in receipts.items():
        data = h.AUDIT / "figures" / name
        assert sha256(data.read_bytes()).hexdigest() == row["sha256"]
        with Image.open(data) as im:
            assert im.size == (int(row["width"]), int(row["height"]))
    for key, row in plates.items():
        assert row["sheet"] in receipts and row["numbered"] in receipts
        sheet = plate_link(h.AUDIT, "figures/" + row["sheet"])
        assert f"[{key}]({sheet})" in guide
        for axis, offset, field in [("x", 67, "left"), ("y", 181, "top")]:
            transformed = (int(row[axis])-int(row[field])+.5)*int(row["scale"]) - .5 + offset
            assert abs(int(row[f"overlay_{axis}"])-transformed) <= .5


def test_eyewitness_field_accounts_and_motion():
    raw = h.indexed(read_csv(h.SOURCE / "observer-sites.csv"), "site")
    located = h.indexed(ledger("observer-locations"), "site")
    depths = ledger("observer-depths")
    assert len(raw) == 29 and len(located) == 21
    assert located.keys() == {k for k, r in raw.items() if r["x_px"]}
    assert [r["site"] for r in depths] == ["20N", "22N", "22N", "50Ea", "75N"]
    assert {r["site"] for r in depths} == {k for k, r in raw.items() if r["evidence"] == "estimate"}
    assert (raw["18N"]["evidence"], raw["8SE"]["evidence"]) == ("drift", "unquantified_absence")
    assert [r["from_mm"] for r in depths] == ["25.4", "50.8", "38.1", "6.35", "4.7625"]
    assert [r["to_mm"] for r in depths] == ["", "", "", "9.525", "6.35"]
    assert {k for k in ("50Ea", "75N") if k in located} == set()
    for site in ["20N", "22N"]:
        row = located[site]
        assert row["nearest_accepted"] == "MSH-USGS-259-B3"
        assert float(row["accepted_m"]) > 3000 > float(row["screen_m"]) > 1000
        assert abs(float(row["from_survey_vent_m"]) - float(site[:-1])*1000) < 700
    assert float(located["20N"]["symbol_m"]) < float(located["20N"]["screen_m"])
    controls = ledger("observer-registration")
    assert Counter(r["role"] for r in controls) == {"fit": 5, "check": 4}
    assert max(float(r["mismatch_m"]) for r in controls) <= 365
    registration = json.loads((h.AUDIT / "observer-registration.json").read_text())
    assert 9.97 < registration["recovered_bar_km"] < 10
    assert not {h.observers.point(r) for r in located.values()} & {
        (float(r["Lon"]), float(r["Lat"])) for r in read_csv(h.FITTING)}


def test_eyewitness_terrain_and_spatial_screen():
    scenarios = ledger("observer-scenarios")
    assert len(scenarios) == 16
    for row in scenarios:
        if row["scenario"].startswith("map"):
            assert int(row["points"]) == 145
        else:
            start, end = {"50Ea": (52, 55), "75N": (76, 83)}[row["site"]]
            assert start < float(row["vent_min_km"]) < float(row["vent_max_km"]) < end
            assert float(row["excluded_m"]) > 6800 and float(row["accepted_m"]) > 11000
    for site in ("50Ea", "75N"):
        counts = [int(r["points"]) for r in scenarios if r["site"] == site]
        assert 0 < counts[0] < counts[1] < counts[2]
    # Challenge the distance pruning against brute force, including outlying candidates.
    lon = np.array([-121., -122., -123.])
    lat = np.array([46., 46.2, 47.])
    sites = {"a": (-121., 46.4), "b": (-123., 47.1), "c": (-110., 50.)}
    reference = min(h.observers.nearest(p, sites) for p in zip(lon, lat, strict=True))
    assert h.observers.near_any(lon, lat, sites) == reference


def test_chronology_preserves_disputed_fields_and_open_windows():
    rows = ledger("durant-chronology")
    assert len(rows) == 9
    spokane = [r for r in rows if r["place"] == "Spokane WA"]
    assert [r["kind"] for r in spokane] == ["halo", "cloud", "onset"]
    for row in spokane:
        assert row["zone"] == "10" and row["closest_zone"] == "11"
        assert float(row["stated_zone_error_m"]) > 450000 and float(row["closest_zone_error_m"]) < 4
    assert rows[6]["end_utc"] == "1980-05-19T09:00Z" and float(rows[6]["closest_zone_error_m"]) > 210
    assert rows[-1]["kind"] == "onset_window" and rows[-1]["closest_fit"] == "MSH-TB22"
    assert float(rows[-1]["separation_m"]) < 6
    samples = h.indexed(ledger("time-aliquots"), "sample")
    assert len(samples) == 8 and len({r["event"] for r in samples.values()}) == 7
    assert samples["ODWALV3X"]["event"] == "ODWALV3O"
    assert {k: r["differences"] for k, r in samples.items() if r["differences"]} == {
        "ODWALV2O": "si", "ODWALV3O": "ti"}
    assert samples["ODMMIL1O"]["start_utc"] == samples["ODMMIL2O"]["end_utc"] == ""
    assert samples["ODMMIL1O"]["end_utc"] == samples["ODMMIL2O"]["start_utc"] == "1980-05-19T04:00Z"
    for row in [*samples.values(), *rows]:
        assert not {"thickness", "load", "flux"} & row.keys()


def test_skille_1983_table_means_and_site_types():
    study = read_csv(h.SOURCE / "skille-1983.csv")
    assert len(study) == 26 and [int(r["row"]) for r in study] == list(range(1, 27))
    assert [r["row"] for r in study if r["site_type"] == "terrestrial"] == ["25", "26"]
    values = np.array([[float(x) for x in list(r.values())[3:]] for r in study])
    assert np.sum(values[:24, 1] > values[:24, 0]) == 19
    np.testing.assert_allclose(np.round(values.mean(axis=0), 1), [5.5, 7.6, 32.3, 40.9])
    np.testing.assert_allclose(np.round(values[:24].mean(axis=0), 2), [5.45, 7.65, 34.66, 42.46])
    np.testing.assert_array_equal(values[-2:, :2], [[3.0, 4.7], [9., 9.]])


def test_matched_fields_are_signed_and_reproduce_spatial_contrasts():
    meta = json.loads((h.AUDIT / "field-comparison.json").read_text())
    assert meta["archived"]["input_sha256"] == h.PREVIOUS_SHA256
    assert meta["new"]["input_sha256"] == volume.digest(h.FITTING)
    for file, key in [("observer-depths", "observer_depths"), ("observer-scenarios", "observer_scenarios"),
                      ("ritzville-external", "ritzville")]:
        assert meta[f"{key}_sha256"] == volume.digest(h.AUDIT / f"{file}.csv")
    for name, checksum in meta["products_sha256"].items():
        assert checksum == volume.digest(h.AUDIT / name)
    for tag in ("archived", "new"):
        for rule in meta[tag]["superlevel_by_cm"].values():
            assert abs(rule["order4"]["area_km2"]-rule["order8"]["area_km2"]) < 1.
            assert abs(rule["order4"]["volume_km3"]-rule["order8"]["volume_km3"]) < 1e-6
        fine = meta[tag]["superlevel_by_cm"]["0.01"]["order8"]
        coarse = meta[tag]["superlevel_by_cm"]["0.05"]["order8"]
        assert fine["area_km2"] > coarse["area_km2"]
        assert coarse["volume_km3"] < fine["volume_km3"] < meta[tag]["volume_km3"]
        assert round(fine["volume_km3"], 3) == {"archived": 3.724, "new": .551}[tag]
    def change(key):
        return (meta["archived"]["cumulative_km3_by_chart_km"][key] -
                meta["new"]["cumulative_km3_by_chart_km"][key])
    difference = meta["archived"]["volume_km3"] - meta["new"]["volume_km3"]
    assert .89 < change("10")/difference < .90
    sites = ledger("field-sites")
    assert [r["id"] for r in sites] == [r["EvidenceID"] for r in read_csv(h.REPORTED)]
    for near, far, low, high, size, below in [(10, 25, 48, 68, 9, 9), (10, 25, 0, 360, 22, 20),
                                             (200, 350, 58, 78, 32, 30)]:
        selected = [r for r in sites[:180] if near <= float(r["range_km"]) <= far
                    and low <= float(r["bearing_deg"]) <= high]
        assert len(selected) == size
        assert sum(float(r["new_primary_cm"]) < float(r["measurement_cm"]) for r in selected) == below
    for r in ledger("field-ritzville"):
        for tag in ("archived", "new"):
            positive = r["kind"] == "measurement"
            keys = ("p975" if positive else "p025", "screen_high" if positive else "screen_low",
                    "shorten_from_A", "shorten_from_F")
            for key in keys:
                value = float(r[f"{tag}_{key}_cm"])
                assert value < float(r["value_cm"]) if positive else value > float(r["value_cm"])
    for row in ledger("field-observers"):
        if row["site"] == "75N":
            assert max(float(row[f"{k}_map_max_mm"]) for k in ("archived", "new")) < 4.7625
