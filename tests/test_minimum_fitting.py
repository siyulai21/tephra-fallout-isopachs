"""Guard the source, likelihood, held-out and model-plot meanings of the four observations."""
from collections import Counter
import csv
import json
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba_array
import numpy as np
import pytest
from scipy.stats import norm

from benchmarks.minimum_fit_inputs import sum_beds, verify, verify_bed_sums
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import data_directory, datasets
from src.empirical_isopach.core.distributions import LogMixture
from src.empirical_isopach.core.fitting import MARKER, fitting_bytes, model_input
from src.empirical_isopach.support import SupportMesh
from src.empirical_isopach.visualization.deposit_maps import plot_observations
from src.empirical_isopach.visualization.maps import observations


def test_minimum_has_point_likelihood_and_symbol_while_bounds_keep_their_events(tmp_path):
    src = tmp_path / "field.csv"
    src.write_text("Lon,Lat,Vent Lon,Vent Lat,Kind,Thickness,Limit_cm,Lower_cm,Upper_cm,LogSD\n"
                   "1,1,0,0,measurement,4,,,,0.2\n2,2,,,lower_limit,,4,,,0.2\n"
                   "3,3,,,upper_limit,,4,,,0.2\n4,4,,,interval,,,2,6,0.2\n"
                   "5,5,,,upper_limit,,4,,,0.2\n")
    before = sha256(src.read_bytes()).digest()
    target = model_input(src, tmp_path / "run")
    assert target != src and model_input(target, tmp_path / "again") == target
    assert sha256(src.read_bytes()).digest() == before
    data, meta = audited_data(target)
    assert meta["reported_source_sha256"] == before.hex()
    order = np.argsort(data.row_ids)
    points = data.subset(order)
    np.testing.assert_array_equal(points.censored, [False, False, True, True, True])
    np.testing.assert_array_equal(points.reported_bounds().censored, [False, True, True, True, True])
    np.testing.assert_array_equal(points.reported_minimum, [False, True, False, False, False])
    np.testing.assert_array_equal(points.log_sd, [0.2] * 5)
    assert meta["minimum_as_measurement_rows"] == [3]
    field = LogMixture([1.], np.zeros((1, 5)), np.ones((1, 5)))
    expected = [norm.logpdf(np.log(4)), norm.logpdf(np.log(4)), norm.logcdf(np.log(4)),
                np.log(norm.cdf(np.log(6)) - norm.cdf(np.log(2))), norm.logcdf(np.log(4))]
    np.testing.assert_allclose(field.score(points), expected)
    fig, ax = plt.subplots()
    try:
        bounds = [*points.xy.min(axis=0) - 1, *points.xy.max(axis=0) + 1]
        meta["interpreted_upper_limits"] = [{"row_id": 6}]
        handles, count = plot_observations(ax, points, meta, [1, 4], ["blue", "red"], bounds)
        assert count == 5 and [h.get_marker() for h in handles] == ["o", "v", "v", "s", "*"]
        np.testing.assert_allclose(ax.collections[0].get_offsets(), points.xy[:2])
        np.testing.assert_allclose(ax.collections[1].get_offsets(), points.xy[[2]])
        np.testing.assert_allclose(ax.collections[2].get_offsets(), points.xy[[4]])
        np.testing.assert_array_equal(ax.collections[1].get_paths()[0].vertices,
                                      ax.collections[2].get_paths()[0].vertices)
        for collection in ax.collections[:3]:
            assert np.all(collection.get_facecolors() == to_rgba_array("red"))
        # The 2–6 cm interval takes the colour of its lower endpoint.
        np.testing.assert_array_equal(ax.collections[3].get_facecolors(), to_rgba_array("blue"))
        ax.clear()
        observations(ax, points, meta=meta)
        np.testing.assert_allclose(ax.collections[0].get_offsets(), points.xy[:2])
        np.testing.assert_array_equal(ax.collections[2].get_paths()[0].vertices,
                                      ax.collections[3].get_paths()[0].vertices)
    finally:
        plt.close(fig)


def test_all_registered_fitting_rows_recover_the_original_field_evidence():
    for record in datasets():
        verify(record)


def test_geometry_uses_the_same_points_as_independently_reported_measurements():
    mazama = next(r for r in datasets() if r["slug"] == "mazama")
    fit, _ = audited_data(mazama["path"])
    equivalent = replace(fit, reported_minimum=None)
    np.testing.assert_array_equal(SupportMesh(fit).xy, SupportMesh(equivalent).xy)
    # Both the interpolation footprint and the candidate contour levels use all fitted points.
    from src.empirical_isopach.contour_support import candidate_levels
    np.testing.assert_array_equal(candidate_levels(fit), candidate_levels(equivalent))
    np.testing.assert_array_equal(SupportMesh(fit).triangles, SupportMesh(equivalent).triangles)


@pytest.mark.parametrize("slug", ["tambora", "vesuvius-pollena-472"])
def test_phase_translation_preserves_intervals_and_upper_limits(tmp_path, slug):
    """Check qualifiers without treating a companion as an independent all-event survey."""
    record = next(r for r in datasets() if r["slug"] == slug)
    source = data_directory() / record["phases_file"]
    translated = tmp_path / "components.csv"
    translated.write_bytes(fitting_bytes(source))
    kinds = []
    with source.open(encoding="utf-8", newline="") as inp, translated.open(encoding="utf-8", newline="") as out:
        for before, after in zip(csv.DictReader(inp), csv.DictReader(out), strict=True):
            kinds.append(before["Kind"])
            expected = {**before, MARKER: ""}
            if before["Kind"] == "lower_limit":
                expected.update(Kind="measurement", Thickness=before["Limit_cm"], Limit_cm="")
                expected[MARKER] = before["Limit_cm"]
            assert after == expected
    data, _ = audited_data(translated)
    np.testing.assert_array_equal(np.sort(data.row_ids), np.arange(2, len(kinds) + 2))
    kinds = np.asarray(kinds)[data.row_ids - 2]
    np.testing.assert_array_equal(data.reported_minimum, kinds == "lower_limit")
    np.testing.assert_array_equal(data.interval, kinds == "interval")
    np.testing.assert_array_equal(data.censored & ~data.lower_censored, kinds == "upper_limit")
    assert not (data.censored & data.reported_minimum).any()
    np.testing.assert_array_equal(data.reported_bounds().lower_censored & ~data.interval, kinds == "lower_limit")


def test_add_distinct_beds_without_inventing_an_upper_endpoint():
    assert sum_beds("0.6-0.7+0.1-0.2+0.5-0.7") == (
        "interval", None, None, Decimal("1.2"), Decimal("1.6"))
    assert sum_beds("2.3-2.4+0.2-0.3+>1.4") == (
        "lower_limit", None, Decimal("3.9"), None, None)
    assert sum_beds("0.3-0.6+0.2-0.7", incomplete=True) == (
        "lower_limit", None, Decimal("0.5"), None, None)
    for bad in ("", "0", "1+0", "0.5-0.2", ">2-3", "1++2", "1+soil"):
        with pytest.raises(ValueError):
            sum_beds(bad)


def test_oldoinyo_lengai_reconciles_field_register_and_early_sections():
    record = next(r for r in datasets() if r["slug"] == "oldoinyo-lengai-2007")
    verify_bed_sums(record)
    with (data_directory() / record["reported_file"]).open(newline="", encoding="utf-8") as f:
        rows = {r["EvidenceID"]: r for r in csv.DictReader(f)}
    marks = {f"OL-D{i:03}" for i in (1, 5, 7, 9, 15, 16, 17, 18, 25, 28, 29, 30, 33, 34, 35, 36,
                                      37, 38, 39, 50, 51, 76, 84, 97)}
    audit = json.loads((data_directory() / record["audit"]).read_text())
    assert Counter(r["Kind"] for r in rows.values()) == audit["reported_events"]
    numbered = {key for key in rows if key.removeprefix("OL-").isdigit() and len(key) == 6}
    assert numbered == {f"OL-{i:03}" for i in range(1, 147) if i not in {109, 141, 146}}
    assert marks | {"OL-W", "OL-S", "OL-E", "OL-N"} <= rows.keys()
    # Require the new intervals to stay within the original field classes.
    with (data_directory() / "audits/oldoinyo-lengai-2007/a4-ledger.csv").open() as stream:
        ledger = {r["ID"]: r for r in csv.DictReader(stream)}
    assert set(ledger) == marks | {"OL-A4-W1", "OL-A4-NW1"}
    assert Counter(ledger[k]["D9_cm"] for k in marks) == {">10": 7, "<3": 5, "3–10": 12}
    assert sum(item["decision"] == "Refine" for item in ledger.values()) == 21
    for k, item in ledger.items():
        r = rows[k]
        assert not r["Thickness"] and r["Kind"] in {"interval", "upper_limit"}
        lo, hi = float(r["Lower_cm"] or 0), float(r["Upper_cm"] or r["Limit_cm"])
        assert item["retained_cm"] == (f"<{hi:g}" if lo == 0 else f"{lo:g}–{hi:g}")
        if item["D9_cm"] == "<3":
            assert 0 <= lo < hi <= 3
        elif item["D9_cm"] == "3–10":
            assert 3 <= lo < hi <= 10
        elif k == "OL-A4-NW1":
            assert (lo, hi) == (4, 8)
        else:
            assert (lo, hi) == (11.7, 34)
        if item["decision"] == "Refine":
            assert float(item["offset_px"]) <= 1.5
    for key, limits in (("OL-D009", ("2", "3")), ("OL-D051", ("0.4", "1"))):
        assert (rows[key]["Lower_cm"], rows[key]["Upper_cm"]) == limits
    assert rows["OL-066"]["Lon"] == "35.88070000"
    assert rows["OL-068"]["Thickness"] == "8.7"
    assert rows["OL-122"]["Limit_cm"] == "2.7"
    assert rows["OL-W"]["Limit_cm"] == "51"
    assert (rows["OL-S"]["Lower_cm"], rows["OL-S"]["Upper_cm"]) == ("84", "85")
    assert rows["OL-E"]["Limit_cm"] == "1"
    with (data_directory() / record["phases_file"]).open(newline="", encoding="utf-8") as f:
        phases = {p["EvidenceID"]: p for p in csv.DictReader(f)}
    assert Counter(r["Kind"] for r in phases.values()) == audit["bed_sums"]["phase_events"]
    assert {r["SectionID"] for r in phases.values()} == rows.keys()
    near = phases["OL-N"]
    assert (near["Lower_cm"], near["Upper_cm"]) == ("5", "6")
    assert (near["SequenceScope"], near["SectionCompleteness"]) == ("undifferentiated_distal", "complete")
    for key in marks | {"OL-N", "OL-A4-W1", "OL-A4-NW1"}:
        assert phases[key]["SectionID"] == key
        for field in ("Lat", "Lon", "Kind", "Limit_cm", "Lower_cm", "Upper_cm"):
            assert rows[key][field] == phases[key][field]
    # Table A.1 reports one texture per bed except the site 84 entry.
    assert sum("Grain code " in r["Reference"] for r in phases.values() if "Table A.1" in r["Reference"]) == 420
    assert "Grain code FA/CA." in phases["OL-047-B04"]["Reference"]
    assert "Grain code F." in phases["OL-055-B04"]["Reference"]
    assert "Grain code" not in phases["OL-084-B01"]["Reference"]
    assert {p["SectionID"] for p in phases.values()} == rows.keys()
    assert phases["OL-E"]["Phases"] == "Opening"
    assert phases["OL-S"]["SequenceScope"] == "cumulative_all"
    assert phases["OL-013-B03"]["Limit_cm"] == "1.4"
    assert phases["OL-112-B02"]["Upper_cm"] == "0.7"
    subsets = {k: p for k, p in phases.items() if p["SequenceScope"] == "phase_subset"}
    boma = subsets.pop("OL-Bo-B01")
    assert (boma["Phases"], boma["PhaseAttribution"]) == ("Opening|Opening+EarlyAsh", "ambiguous")
    assert (boma["Lower_cm"], boma["Upper_cm"], boma["SectionCompleteness"]) == ("5", "6", "partial")
    assert (rows["OL-Bo"]["Kind"], rows["OL-Bo"]["Limit_cm"]) == ("lower_limit", "5")
    east = subsets.pop("OL-East-B01")
    assert (east["Thickness"], east["SectionCompleteness"], east["PhaseAttribution"]) == (
        "1", "partial", "ambiguous")
    assert east["Phases"] == "Opening|EarlyAsh|Opening+EarlyAsh"
    assert (rows["OL-East"]["Kind"], rows["OL-East"]["Limit_cm"]) == ("lower_limit", "1")
    assert all(p["PhaseAttribution"] == "unknown" for p in subsets.values())
    assert (rows["OL-E"]["Lon"], rows["OL-E"]["Lat"]) == ("35.87788189", "-2.63354610")
    cap = phases["OL-W-B01"]
    assert (cap["Thickness"], cap["Phases"], cap["PhaseAttribution"], cap["SequenceScope"]) == (
        "0.05", "Apr05", "certain", "single_phase")
    west = [p for p in phases.values() if p["SectionID"] == "OL-W"]
    assert all(p["SectionCompleteness"] == "partial" for p in west)
    assert all(p["PhaseAttribution"] == "unknown" for p in west[1:])
    # de Moor (2013), Table A10. Depth contacts, in centimetres from the surface.
    depth = Decimal(0)
    for bed, base in zip(west, ("0.05", "8", "17", "23.5", "26.5", "35.5", "43", "51"), strict=True):
        depth += Decimal(bed["Thickness"])
        assert depth == Decimal(base)


def test_corbetti_station_crosswalk_and_original_qualifiers():
    from benchmarks.minimum_fit_inputs import verify_direct_sections
    from src.empirical_isopach.core.phases import read_phases

    record = next(r for r in datasets() if r["slug"] == "corbetti-wkyp")
    root = data_directory()
    verify_direct_sections(record)
    phase = read_phases(root / record["phases_file"])
    events = json.loads((root / record["audit"]).read_text())["reported_events"]
    assert verify(record) == events["lower_limit"]
    distal = {"TT-2", "CHT-1", "GGT-1", "BA-T3", "HKT-1", "WT-1"}
    assert distal <= {r.evidence for r in phase.readings if r.scope == "undifferentiated_distal"}

    with (root / record["reported_file"]).open() as stream:
        rows = {r["EvidenceID"]: r for r in csv.DictReader(stream)}
    assert Counter(r["Kind"] for r in rows.values()) == events
    assert Counter(r.section for r in phase.readings) == Counter(rows.keys())
    with (root / record["audit"]).with_name("field-marks.csv").open() as stream:
        marks = list(csv.DictReader(stream))
    assert len({r["SectionID"] for r in marks}) == len(marks) == 31
    for i, mark in enumerate(marks, 1):
        row = rows[mark["SectionID"]]
        assert mark["Mark"] == f"F{i:02}" and mark["Mark"] in row["Reference"]
        lon = 38.5 + (float(mark["x"]) - 1917) / 3606
        lat = 7 + (2310 - float(mark["y"])) / 3612
        offset = np.hypot((float(row["Lon"]) - lon) * 110440, (float(row["Lat"]) - lat) * 110590)
        if i == 1:
            assert not mark["Check_m"] and offset < 6
        else:
            assert round(offset) == int(mark["Check_m"]) <= 53
        literal = mark["Workbook_cm"] or mark["Map_cm"]
        assert literal == mark["Used_cm"]
        assert literal == (">" + row["Limit_cm"] if row["Kind"] == "lower_limit" else row["Thickness"])

    assert rows["MER279-1"]["Lat"] != rows["MER279-2"]["Lat"]
    assert rows["MER279-1"]["Thickness"] == "246" and rows["MER279-2"]["Limit_cm"] == "133"
    assert {k: r["Limit_cm"] for k, r in rows.items() if r["Kind"] == "upper_limit"} == {
        "CHT-1": "0.5", "GGT-1": "1",
    }
    for k, metres in (("CB06", "2.43"), ("CB15", "1.87"), ("CB43", "4.95"), ("CB38", "3")):
        assert Decimal(rows[k]["Thickness"]) == Decimal(metres) * 100


def test_al_madinah_composite_and_map_registration():
    from benchmarks.minimum_fit_inputs import verify_direct_sections
    from src.empirical_isopach.core.phases import read_phases

    record = next(r for r in datasets() if r["slug"] == "al-madinah-1256")
    root = data_directory()
    verify_direct_sections(record)
    assert verify(record) == 13
    phases = read_phases(root / record["phases_file"])
    assert sum(r.scope == "cumulative_all" for r in phases.readings) == 110
    assert sum(r.scope == "undifferentiated_distal" for r in phases.readings) == 14

    with (root / record["reported_file"]).open() as stream:
        rows = {r["EvidenceID"]: r for r in csv.DictReader(stream)}
    with (root / record["audit"]).with_name("field-marks.csv").open() as stream:
        marks = list(csv.DictReader(stream))
    assert len(rows) == len(marks) == len({m["SectionID"] for m in marks}) == 124
    assert {m["C_ID"] for m in marks if m["C_ID"]} == {f"C{i:03d}" for i in range(1, 122)}
    assert {m["SectionID"] for m in marks if not m["M_cm"]} == {"C005", "C008", "C010"}
    assert {m["SectionID"] for m in marks if not m["C_ID"]} == {"M021", "M085", "M086"}
    assert sum(bool(m["C_cm"]) and bool(m["M_cm"]) and m["C_cm"] != m["M_cm"] for m in marks) == 8

    # Transfer the three conference-only spots through the 118 common positions.
    def points(prefix):
        return np.array([[float(m[prefix + k] or "nan") for k in ("_x", "_y")] for m in marks])

    journal, early, station = map(points, ("M", "C", "Station"))
    paired = np.isfinite(journal[:, 0]) & np.isfinite(early[:, 0])
    common = np.column_stack((journal[paired], np.ones(paired.sum())))
    matrix = np.linalg.lstsq(common, early[paired], rcond=None)[0]
    assert np.linalg.norm(common @ matrix - early[paired], axis=1).max() < 6
    missing = ~np.isfinite(journal[:, 0])
    journal[missing] = (early[missing] - matrix[2]) @ np.linalg.inv(matrix[:2])

    training = np.array([m["Control"] == "fit" for m in marks])
    check = np.array([m["Control"] == "check" for m in marks])
    assert training.sum() == 25 and check.sum() == 32
    scale, offset = np.array([np.polyfit(x[training], y[training], 1)
                              for x, y in zip(journal.T, station.T)]).T
    predicted = journal * scale + offset
    assert np.linalg.norm(predicted[check] - station[check], axis=1).max() < 3.7
    for m, (x, y) in zip(marks, predicted, strict=True):
        row = rows[m["SectionID"]]
        assert row["Lon"] == f"{39 + 46 / 60 + (x - 556.5) / 8850:.6f}"
        assert row["Lat"] == f"{24 + 20 / 60 + (562 - y) / 9720:.6f}"
        cm = m["M_cm"] or m["C_cm"]
        assert cm == (row["Thickness"] or row["Limit_cm"])
        if m["SectionID"] == "M027":
            assert m["Used_cm"] == "<2" and row["Kind"] == "upper_limit"
        elif int(cm) < 3:
            assert m["Used_cm"] == ">=" + cm and row["Kind"] == "lower_limit"
        else:
            assert m["Used_cm"] == cm and row["Kind"] == "measurement"


def test_kilauea_field_classes_and_two_coordinate_systems():
    from pyproj import Proj, Transformer

    from benchmarks.minimum_fit_inputs import verify_direct_sections
    from src.empirical_isopach.core.phases import read_phases

    record = next(r for r in datasets() if r["slug"] == "kilauea-1924")
    root = data_directory()
    verify_direct_sections(record)
    assert verify(record) == 7
    phases = read_phases(root / record["phases_file"])
    assert sum(r.scope == "cumulative_all" for r in phases.readings) == 193
    assert sum(r.scope == "undifferentiated_distal" for r in phases.readings) == 3
    with (root / record["reported_file"]).open() as stream:
        rows = {r["EvidenceID"]: r for r in csv.DictReader(stream)}
    with (root / record["audit"]).with_name("field-marks.csv").open() as stream:
        marks = {m["SectionID"]: m for m in csv.DictReader(stream)}
    assert len(rows) == 196 and set(marks) - rows.keys() == {"D193"}
    assert marks["D193"]["decision"] == "unresolved"

    # Fit the two graticule coordinates independently on opposing edge ticks.
    lon = np.linalg.lstsq([[198, 43, 1], [2613, 43, 1], [162.5, 2636, 1], [1975.5, 2636, 1]],
                          -155 - np.array([19, 15, 19, 16])/60, rcond=None)[0]
    lat = np.linalg.lstsq([[2, 332.5, 1], [2, 2243, 1], [2674, 367, 1], [2674, 2278.5, 1]],
                          19 + np.array([26, 23, 26, 23])/60, rcond=None)[0]
    matrix = np.column_stack((lon, lat))
    np.testing.assert_allclose([1387, 1364, 1] @ matrix, phases.vent, rtol=0, atol=5.1e-7)
    old = Proj("+proj=poly +lon_0=-155.375 +lat_0=19.25 +ellps=clrk66 +units=m")
    wgs = Transformer.from_crs(4135, 4326, always_xy=True)
    for key, row in rows.items():
        m = marks[key]
        assert m["decision"] == "fit"
        x, y = int(m["x"]), int(m["y"])
        if key.startswith("J"):
            # The sheet uses the local island datum. Compare within 15 m across PROJ grids.
            xy = old(-13956.992734 + (x+.5)*127/24, 29671.251702 - (y+.5)*127/24, inverse=True)
            np.testing.assert_allclose(wgs.transform(*xy), [float(row["Lon"]), float(row["Lat"])],
                                       rtol=0, atol=.00013)
            kind, value = {"J01": ("upper_limit", "0.3175"), "J02": ("lower_limit", "20.32"),
                           "J03": ("measurement", "0.3175"), "J04": ("measurement", "1.27")}[key]
            assert m["unit"] == "in" and (row["Kind"], row["Thickness"] or row["Limit_cm"]) == (kind, value)
            continue
        np.testing.assert_allclose([x, y, 1] @ matrix, [float(row["Lon"]), float(row["Lat"])],
                                   rtol=0, atol=5.1e-7)
        reading, label = m["reading"], m["numeral"]
        assert m["unit"] == "cm"
        if reading in ("<1", ">50"):
            assert row["Kind"] == ("upper_limit" if reading == "<1" else "lower_limit")
            assert row["Limit_cm"] == reading[1:]
        else:
            lower, upper = reading.split("–")
            if label and float(lower) <= float(label) <= float(upper):
                assert row["Kind"] == "measurement" and row["Thickness"] == label
            else:
                assert row["Kind"] == "interval"
                assert (row["Lower_cm"], row["Upper_cm"]) == (lower, upper)
    assert marks["D120"]["numeral"] == "10" and rows["D120"]["Lower_cm"] == "20"
    assert marks["D191"]["numeral"] == "1" and rows["D191"]["Kind"] == "upper_limit"


def test_cerro_negro_native_grid_phase_components_and_reported_minima():
    from pyproj import Geod, Transformer
    from pyproj.aoi import AreaOfInterest

    from src.empirical_isopach.core.phases import design, read_phases

    record = next(r for r in datasets() if r["slug"] == "cerro-negro-1995")
    verify_bed_sums(record)
    root = data_directory()
    with (root / record["reported_file"]).open(encoding="utf-8", newline="") as f:
        rows = {r["EvidenceID"]: r for r in csv.DictReader(f)}
    with (root / record["audit"]).with_name("utm.csv").open(encoding="utf-8", newline="") as f:
        native = list(csv.DictReader(f))
    assert len(native) == 81
    assert rows.keys() - {r["SectionID"] for r in native} == {"MP", "WSW", "HE", "F4", "LM"}
    assert all(row["Kind"] == "lower_limit" for row in rows.values())
    grid = Transformer.from_crs(26716, 4326, always_xy=True, allow_ballpark=False,
                                area_of_interest=AreaOfInterest(-87., 12.3, -86.6, 12.65))
    for i, point in enumerate(native, 1):
        key = point["SectionID"]
        assert key == f"K{i:02d}" and int(point["line"]) == i + 4
        assert point["cm"] == rows[key]["Limit_cm"]
        lonlat = grid.transform(float(point["E_NAD27_16N_m"]), float(point["N_NAD27_16N_m"]))
        np.testing.assert_allclose(lonlat, [float(rows[key][k]) for k in ("Lon", "Lat")],
                                   atol=5.1e-7, rtol=0)
    assert (native[-1]["N_NAD27_16N_m"], rows["K81"]["Limit_cm"]) == ("1384326.5", "0.2")
    assert rows["MP"]["Limit_cm"] == "0.05"
    assert rows["WSW"]["Beds_cm"] == "2+1.1+10" and rows["WSW"]["Limit_cm"] == "13.1"
    table = read_phases(root / record["phases_file"])
    proxy = Geod(ellps="WGS84").fwd(*table.vent, 247.5, 3200)[:2]
    np.testing.assert_allclose(proxy, [float(rows["WSW"][k]) for k in ("Lon", "Lat")],
                               atol=5.1e-7, rtol=0)
    with (root / record["audit"]).with_name("controls.csv").open(encoding="utf-8", newline="") as f:
        controls = list(csv.DictReader(f))
    assert len(controls) == 12 and "F1" not in rows and "F2" not in rows
    hotel = [r for r in controls if r["Station"] == "HE"][:3]
    assert all(a["window_end_local"] <= b["window_start_local"] for a, b in zip(hotel, hotel[1:]))
    assert sum(float(r["thickness_printed"]) for r in hotel) / 10 == float(rows["HE"]["Limit_cm"])
    assert rows["F4"]["Limit_cm"] == next(r["reported_cm"] for r in controls if r["Station"] == "F4")
    for point in controls:
        if point["Station"] in rows:
            lonlat = grid.transform(float(point["UTM16N_NAD27_E_m"]), float(point["UTM16N_NAD27_N_m"]))
            np.testing.assert_allclose(lonlat, [float(rows[point["Station"]][k]) for k in ("Lon", "Lat")],
                                       atol=5.1e-7, rtol=0)
    assert len(table.readings) == len(rows) + 2  # WSW has three distinct readings
    front, = [r for r in controls if r["Station"] == "LM"]
    assert front["reported_cm"] == rows["LM"]["Limit_cm"] == "5"
    assert {r.phases for r in table.readings if r.section == "LM"} == {"A+B+M|A+M|B+M|M"}
    assert {r.phases for r in table.readings if r.section == "HE"} == {"M"}
    assert {r.phases for r in table.readings if r.section == "WSW"} == {"A", "B", "M"}
    assert {r.phases for r in table.readings if r.section == "MP"} == {"P"}
    survey = [r for r in table.readings if r.section.startswith("K")]
    assert len(survey) == 81
    assert {(r.scope, r.attribution, r.phases) for r in survey} == {
        ("phase_subset", "ambiguous", "A+B+M|A+M|B+M|M")
    }
    op = design(table, ["P", "A", "B", "M", "T"], undifferentiated_as_total=False)
    assert len(op.operators) == len(table.readings) and not op.unresolved


def test_sii_aks_reconcile_survey_positions_and_fall_qualifiers():
    import json
    import re
    from pyproj import Transformer

    from benchmarks.minimum_fit_inputs import verify_direct_sections
    from src.empirical_isopach.core.phases import read_phases

    root = data_directory()
    record = next(r for r in datasets() if r["slug"] == "sii-aks-1700")
    verify_direct_sections(record)
    assert verify(record) == 25
    phases = read_phases(root / record["phases_file"])
    assert all(r.scope == "cumulative_all" for r in phases.readings)
    folder = (root / record["audit"]).parent

    def index(path, key):
        with path.open() as stream:
            return {r[key]: r for r in csv.DictReader(stream)}

    rows = index(root / record["reported_file"], "EvidenceID")
    table = index(folder / "field.csv", "row")
    marks = index(folder / "marks.csv", "mark")
    inventory = json.loads((root / record["archive_evidence"]).read_bytes())
    archive = {r["id"]: r for r in inventory["sites"]}
    assert {key: r["reading"] for key, r in archive.items()} == {
        "T15": "inspected_no_bed", "T55": "inspected_no_bed",
        "T69": "inspected_no_bed", "G44": "unclear_thickness",
    }
    assert set(table) == {f"T{i:02}" for i in range(1, 97)}
    assert set(marks) == {f"G{i:02}" for i in range(1, 58)}
    assert marks["G48"]["label_cm"] == "10000" and marks["G48"]["decision"] == "edifice"
    assert rows.keys() == {key for key, r in (table | marks).items() if r["decision"] == "fit"}
    assert len(rows) == 118 and rows.keys().isdisjoint(archive)

    def utm(r):
        return np.array([int(r["E_9N_m"]), int(r["N_9N_m"])])

    def pixel(r):
        return [int(r["x"]), int(r["y"]), 1]

    controls = [m for m in marks.values() if m["role"] == "control"]
    assert len(controls) == 5
    affine = np.linalg.lstsq([pixel(m) for m in controls],
                             [utm(table[m["match"]]) for m in controls], rcond=None)[0]
    assert sum(m["role"] == "check" for m in marks.values()) == 22
    shore = json.loads((root / record["audit"]).read_bytes())["shore_check"]
    controls = shore["control_row_x_y"]
    matrix = np.linalg.lstsq([[x, y, 1] for _, x, y in controls],
                             [utm(table[f"T{int(i)}"]) for i, _, _ in controls], rcond=None)[0]
    corrected = np.r_[shore["T92_xy"], 1] @ matrix
    np.testing.assert_array_equal(utm(table["T92"]), [507069, 6107586])
    np.testing.assert_array_equal(corrected.round(), [507115, 6107566])
    to_wgs = Transformer.from_crs(32609, 4326, always_xy=True)
    for key, r in (table | marks).items():
        if key in marks:
            point = pixel(r) @ affine
            np.testing.assert_array_equal(utm(r), point.round())
            distances = {k: np.linalg.norm(point - utm(t)) for k, t in table.items()}
            if r["match"]:
                assert r["decision"] == "same pit" and distances[r["match"]] < 2.4
                assert key not in rows
                continue
            assert min(distances.values()) > 13
            if key == "G48":
                continue
            value = r["label_cm"] + (" min" if r["colour"] == "orange" else "")
        else:
            if r["decision"].startswith("repeat"):
                original = table[r["decision"].split()[1]]
                assert key in {"T24", "T25", "T26"} and original["decision"] == "fit"
                assert all(r[k] == original[k] for k in ("E_9N_m", "N_9N_m", "entry_cm"))
                continue
            value = r["entry_cm"]
        location = corrected.round() if key == "T92" else utm(r)
        lon, lat = to_wgs.transform(*location)
        if key in archive:
            assert r["decision"] == "archive" and float(value) == 0
            given = [archive[key]["longitude"], archive[key]["latitude"]]
        else:
            row = rows[key]
            given = [float(row["Lon"]), float(row["Lat"])]
            if value.endswith(" min"):
                assert (row["Kind"], row["Limit_cm"]) == ("lower_limit", value[:-4])
            elif value.endswith(" var"):
                assert row["Kind"] == "interval"
                assert [row["Lower_cm"], row["Upper_cm"]] == re.split(r"\s*[-–]\s*", value[:-4])
            else:
                assert (row["Kind"], row["Thickness"]) == ("measurement", value)
        np.testing.assert_allclose([lon, lat], given, rtol=0, atol=5.1e-7)


def test_sii_aks_shore_correction_keeps_the_pits_on_land():
    import json
    from pyproj import Transformer
    import shapely

    from benchmarks.principal_input_geography import sii_aks_lakes

    root = data_directory()
    record = next(r for r in datasets() if r["slug"] == "sii-aks-1700")
    lakes, source = sii_aks_lakes()
    raw = (root.parent / source["file"]).read_bytes()
    assert source["sha256"] == sha256(raw).hexdigest()
    keys = {f["properties"]["WATERBODY_KEY"] for f in json.loads(raw)["features"]}
    assert keys == {329313067, 329313207}
    project = Transformer.from_crs(4326, 32609, always_xy=True)
    water = shapely.transform(shapely.union_all(lakes), project.transform, interleaved=False)
    with (root / record["reported_file"]).open() as stream:
        pits = {r["EvidenceID"]: shapely.Point(project.transform(float(r["Lon"]), float(r["Lat"])))
                for r in csv.DictReader(stream)}
    assert min(water.distance(p) for p in pits.values()) > 12
    printed = shapely.Point(507069, 6107586)
    assert water.contains(printed)
    assert water.boundary.distance(printed) == pytest.approx(31.6, abs=.1)
    assert water.distance(pits["T92"]) == pytest.approx(13.4, abs=.1)



def test_kelud_field_table_sections_and_receiving_sites():
    import json
    from pyproj import Transformer

    from src.empirical_isopach.core.phases import design, read_phases

    record = next(r for r in datasets() if r["slug"] == "kelud-2014")
    root = data_directory()
    folder = (root / record["audit"]).parent
    audit = json.loads((root / record["audit"]).read_bytes())
    for name, digest in audit["files"].items():
        assert sha256((root / name).read_bytes()).hexdigest() == digest
    verify_bed_sums(record)
    assert verify(record) == 4

    def index(path, key):
        with path.open() as stream:
            return {r[key]: r for r in csv.DictReader(stream)}

    rows = index(root / record["reported_file"], "EvidenceID")
    table = index(folder / "field.csv", "SectionID")
    marks = index(folder / "marks.csv", "ID")
    dunes = index(folder / "dunes.csv", "ID")
    selected = {i for i, r in (marks | dunes).items() if r["decision"] in {"fit", "minimum"}}
    assert len(rows) == 148 and rows.keys() == table.keys() | selected | {"H1", "H2", "H3"}
    phases = read_phases(root / record["phases_file"])
    assert len(phases.readings) == 159
    joint = design(phases, ["TFa", "TFb", "B", "D1", "D2", "K115"], undifferentiated_as_total=False)
    assert len(joint.operators) == 110 and len(joint.unresolved) == 49

    # Reconstitute the BOM, header and original CRLF separators of MOESM4.
    assert list(table) == [f"U{i:02}" for i in range(1, 82)]
    columns = list(table["U01"])[1:]
    lines = [",".join(columns), *[",".join(r[k] for k in columns) for r in table.values()]]
    assert sha256("\r\n".join(lines).encode("utf-8-sig")).hexdigest() == audit["source_sha256"][
        "13617_2020_100_MOESM4_ESM.csv"]
    utm = Transformer.from_crs(4326, 32749, always_xy=True)
    for key, r in table.items():
        lon, lat = float(r["long"]), float(r["lat"])
        assert (rows[key]["Lon"], rows[key]["Lat"]) == (f"{lon:.6f}", f"{lat:.6f}")
        assert Decimal(rows[key]["Thickness"]) * 10 == Decimal(r["thickness_mm"])
        np.testing.assert_allclose(utm.transform(lon, lat), [float(r["easting"]), float(r["northing"])],
                                   rtol=0, atol=.51)
    checks = index(folder / "ugm-map.csv", "SectionID")
    xy = np.array([[float(table[i]["long"]), float(table[i]["lat"]), 1] for i in checks])
    pixels = np.array([[float(r["x"]), float(r["y"])] for r in checks.values()])
    residual = xy @ np.linalg.lstsq(xy, pixels, rcond=None)[0] - pixels
    assert len(checks) == 60 and np.sqrt(np.mean(np.sum(residual**2, axis=1))) < .5

    # Re-register the shared field marks. Hold out every non-control pair.
    transform = np.asarray(audit["N2_to_M2"]["xy1"])
    for key, r in marks.items():
        if r["figure"] == "N2" and key != "N89":
            other = marks["M" + key[1:]]
            x, y = np.array([float(r["x"]), float(r["y"]), 1]) @ transform
            assert np.hypot(float(other["x"]) - x, float(other["y"]) - y) < 3
            if key in rows:
                assert rows[key]["Lon"] == f"{112 + (x - 1055.5) / 544.5:.6f}"
                assert rows[key]["Lat"] == f"{-8 + (483 - y) / 545:.6f}"
    assert {i for i in rows if rows[i]["Kind"] == "lower_limit"} == {"M210", "M217", "M219", "W3"}
    assert rows["M210"]["Limit_cm"] == "15" and rows["M217"]["Limit_cm"] == "37"
    assert rows["M334"]["Beds_cm"] == "26+1+4" and rows["GF3"]["Beds_cm"] == "2+3"
    assert (rows["GT1"]["Lower_cm"], rows["GT1"]["Upper_cm"]) == ("4.5", "5.5")
    assert len(dunes) == 25 and dunes.keys() & rows.keys() == {"P01", "P05"}
    for key in dunes.keys() & rows.keys():
        assert rows[key]["Kind"] == "upper_limit" and rows[key]["Limit_cm"] == "1"
        np.testing.assert_allclose(utm.transform(float(rows[key]["Lon"]), float(rows[key]["Lat"])),
                                   [int(dunes[key]["E_49S"]), int(dunes[key]["N_49S"])], rtol=0, atol=.1)
    archive = json.loads((root / record["archive_evidence"]).read_bytes())
    assert len(archive["sites"]) == 28 and rows.keys().isdisjoint(r["id"] for r in archive["sites"])


def test_santa_maria_separate_sections_and_distal_readings():
    from src.empirical_isopach.core.phases import design, read_phases

    record = next(r for r in datasets() if r["slug"] == "santa-maria-1902")
    verify_bed_sums(record)
    root = data_directory()
    phases = read_phases(root / record["phases_file"])
    joint = design(phases, ["P", "S", "R", "A"], undifferentiated_as_total=False)
    assert len(joint.operators) == 55 and len(joint.unresolved) == 31
    with (root / record["reported_file"]).open(encoding="utf-8") as stream:
        rows = {r["EvidenceID"]: r for r in csv.DictReader(stream)}
    with (root / record["phases_file"]).open(encoding="utf-8") as stream:
        components = list(csv.DictReader(stream))
    assert {r["SectionID"] for r in components} == rows.keys() | {"GL02"}
    for section, thicknesses in [("GL02", ["23", "10", "9", "3.5"]), ("GL03", ["23", "7", "8", "2"])]:
        parts = [p for p in components if p["SectionID"] == section]
        assert [p["Phases"] for p in parts] == ["P", "S", "R", "A"]
        assert [p["Thickness"] for p in parts] == thicknesses
    assert "GL02" not in rows and rows["GL03"]["Thickness"] == "40"
    assert rows["GH"]["Thickness"] == "158" and rows["GN"]["Beds_cm"] == "152+58"
    assert rows["O24"]["Thickness"] == "0.0001" and "O04" not in rows
    assert rows["O30"]["Thickness"] == "40" and rows["M26"]["Limit_cm"] == "8"
    for p in components:
        if p["SectionID"].startswith(("O", "B", "M")):
            assert (p["Phases"], p["SequenceScope"]) == ("undifferentiated", "undifferentiated_distal")


def test_santa_maria_registration_and_units():
    import json
    from math import atan2, degrees, hypot
    from pyproj import Geod, Transformer

    root = data_directory()
    record = next(r for r in datasets() if r["slug"] == "santa-maria-1902")
    folder = (root / record["audit"]).parent
    receipt = json.loads((root / record["audit"]).read_bytes())
    geod = Geod(ellps="WGS84")
    summit = -91.55171, 14.75709

    def rows(path):
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def project(x, y):
        # Summit symbol and scale bar on the original 900 by 841 pixel plate.
        east, north = float(x) - 232, 746 - float(y)
        return geod.fwd(*summit, degrees(atan2(east, north)), 1000 * hypot(east, north) / 26)[:2]

    def check_position(row, xy):
        assert (row["Lon"], row["Lat"]) == tuple(f"{v:.6f}" for v in xy), row["EvidenceID"]

    inset = rows(folder / "marks.csv")
    for file, digest in receipt["files"].items():
        assert sha256((root / file).read_bytes()).hexdigest() == digest, file
    sites = {r["EvidenceID"]: r for r in rows(root / record["reported_file"])}
    assert len(sites) == receipt["rows_fitted"] == 73
    assert tuple(receipt["vent_lonlat"]) == tuple(round(v, 6) for v in project(182, 787))
    for row in sites.values():
        assert [float(row[k]) for k in ("Vent Lon", "Vent Lat")] == receipt["vent_lonlat"]
    assert {p["ID"] for p in inset} == {k for k in sites if k.startswith("W")}
    for pick in inset:
        row = sites[pick["ID"]]
        check_position(row, project(pick["x"], pick["y"]))
        assert row["Kind"] == "lower_limit" and row["Limit_cm"] == pick["pumice_cm"]
    geo = Transformer.from_crs(32615, 4326, always_xy=True)
    for key, x, y, cm in [("M23", 582187, 1699969, "6"), ("M26", 582768, 1700500, "8"),
                          ("M64", 583181, 1700382, "5")]:
        check_position(sites[key], geo.transform(x, y))
        assert sites[key]["Limit_cm"] == cm and sites[key]["Kind"] == "lower_limit"
    check_position(sites["X01"], geod.fwd(*summit, 315, 3000)[:2])
    check_position(sites["J01"], (-91.574, 14.701))
    inventory = {r["id"] for r in json.loads((folder / "archive-sites.json").read_bytes())["sites"]}
    assert len(inventory) == 25 and sites.keys().isdisjoint(inventory)
    other, = receipt["bed_sums"]["phase_only_sections"]
    assert other["EvidenceID"] == "GL02" and other["Thickness"] == "45.5"
    assert sites["GL03"]["Thickness"] == "40" and "GL02" not in sites
    for place in rows(folder / "places.csv"):
        key = place["ID"]
        if key in {"V", "V2"} or key in inventory:
            continue
        row = other if key == "GL02" else sites[key]
        check_position(row, (float(place["lon"]), float(place["lat"])))
        if key.startswith("O"):
            assert Decimal(row["Thickness"]) * 10 == Decimal(place["source_field"])
    assert {f"O{n:02d}" for n in range(1, 34)} == {k for k in set(sites) | inventory if k.startswith("O")}

def test_sunset_crater_sections_and_station_ledger():
    import json
    from pyproj import Transformer
    from src.empirical_isopach.core.phases import design, read_phases

    root = data_directory()
    record = next(r for r in datasets() if r["slug"] == "sunset-crater-1085")
    verify_bed_sums(record)
    receipt = json.loads((root / record["audit"]).read_bytes())
    folder = (root / record["audit"]).parent
    for path, digest in receipt["files"].items():
        assert sha256((root / path).read_bytes()).hexdigest() == digest, path

    def read(path):
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    sites = {r["EvidenceID"]: r for r in read(root / record["reported_file"])}
    archive = {s["id"] for s in json.loads((root / record["archive_evidence"]).read_bytes())["sites"]}
    ledger = read(folder / "stations.csv")
    pits = read(folder / "pits.csv")
    logs = read(folder / "columns.csv")
    samples = read(folder / "sesar.csv")
    added = [r for r in samples if r["decision"] == "add"]
    matches = [r for r in samples if r["decision"] == "match"]
    assert len(added) == len({r["SectionID"] for r in added}) == 23
    assert {r["SectionID"] for r in added} <= archive
    assert len(matches) == len({r["SectionID"] for r in matches}) == 66
    assert {r["SectionID"] for r in matches} <= {r["SectionID"] for r in ledger}
    assert "NPS-AMP" in archive and len(archive) == 51 and len(sites) == 109 and not archive.intersection(sites)
    assert {r["SectionID"] for r in ledger + pits + logs + added} == sites.keys() | archive
    assert len({(r["Lon"], r["Lat"]) for r in sites.values()}) == len(sites)
    phases = root / record["phases_file"]
    names = ["U1", "U2", "U3", "U4", "U5"]
    op = design(read_phases(phases), names + ["B23", "B34", "B45", "UpperAsh"], undifferentiated_as_total=False)
    assert len(op.operators) == 184 and len(op.unresolved) == 53
    parts = {k: [] for k in sites}
    statuses = {}
    for r in read(phases):
        key = r["SectionID"]
        src = sites[key]
        assert (src["Lon"], src["Lat"]) == (r["Lon"], r["Lat"])
        assert r["Phases"] not in parts[key]
        parts[key].append(r["Phases"])
        status = r["SectionCompleteness"]
        assert statuses.setdefault(key, status) == status
    assert {k for k, v in statuses.items() if v == "complete"} == {
        "SC006", "SC012", "SC039"}
    assert all(statuses[k] == "partial" for k in sites if k.startswith("A"))
    assert sum(v == "partial" for v in statuses.values()) == 106
    nrcs = Transformer.from_crs(26912, 4269, always_xy=True)
    for k, east, north, depth in [
            ("NRCS-20C", 455144, 3913487, "114"),
            ("NRCS-21", 454864, 3915025, "152"), ("NRCS-24", 455675, 3915239, "152"),
            ("NRCS-21C", 455077, 3914703, "122"), ("NRCS-26", 454122, 3915679, "152"),
            ("NRCS-29", 451778, 3915583, "46"), ("NRCS-30", 451533, 3913204, "30"),
            ("NRCS-103", 451999, 3933159, "3"), ("NRCS-104", 456474, 3933159, "3"),
            ("NRCS-115", 459137, 3933788, "3")]:
        lon, lat = nrcs.transform(east, north)
        assert (sites[k]["Lon"], sites[k]["Lat"]) == (f"{lon:.6f}", f"{lat:.6f}")
        assert (sites[k]["Kind"], sites[k]["Limit_cm"], statuses[k]) == ("lower_limit", depth, "partial")
    assert sites["D-060904"]["Beds_cm"] == "10-15" and sites["D-060904"]["Limit_cm"] == "10"
    assert sites["D-1609"]["Limit_cm"] == "5" and not sites["D-1609"]["Beds_cm"]
    assert parts["H14"] == ["lower", "upper"] and sites["H14"]["Beds_cm"] == "13+13"

    xy = Transformer.from_crs(4326, 32612, always_xy=True)
    ll = Transformer.from_crs(32612, 4326, always_xy=True)
    controls = [r for r in ledger if r["mode"] in ("SM1", "SM2 split")]
    assert len(controls) == 65

    def pin(r):
        return [int(r["SM2_x"]), int(r["SM2_y"]), 1]

    x = [pin(r) for r in controls]
    y = [xy.transform(-float(r["SM1_W"]), float(r["SM1_N"])) for r in controls]
    matrix = np.linalg.lstsq(x, y, rcond=None)[0]
    for r in ledger:
        k = r["SectionID"]
        dot = ll.transform(*(pin(r) @ matrix))
        assert (r["SM2_lon"], r["SM2_lat"]) == tuple(f"{v:.6f}" for v in dot)
        beds = [unit for unit in names if r[unit].isdigit()]
        if not beds:
            assert k in archive
            continue
        assert parts[k] == beds
        site = sites[k]
        assert site["Limit_cm"] == r["minimum_cm"] == str(sum(int(r[u]) for u in beds))
        pos = (-float(r["SM1_W"]), float(r["SM1_N"])) if r["mode"] == "SM1" else dot
        assert (site["Lon"], site["Lat"]) == tuple(f"{v:.6f}" for v in pos)
    assert sites["T42"]["Limit_cm"] == "263" and sites["T55"]["Limit_cm"] == "173"
    assert parts["T24"] == ["U1", "U2", "U4"] and parts["T41"] == names[:4]
    for r in pits:
        k = r["SectionID"]
        if r["depth_cm"] == "N/A":
            assert k in archive
            continue
        site = sites[k]
        assert float(site["Limit_cm"]) == float(r["depth_cm"].rstrip("."))
        for col, angle, sign in [("Lon", "longitude_W", -1), ("Lat", "latitude_N", 1)]:
            degree, minutes = r[angle].rstrip("’").split("°")
            assert site[col] == f"{sign * (int(degree) + float(minutes) / 60):.6f}"
    vent = np.array(xy.transform(*receipt["vent_lonlat"]))
    controls = [r for r in logs if r["E12"]]

    def offset(r):
        return np.array([int(r["map_x"]) - 161, 666 - int(r["map_y"])])

    vectors = np.array([offset(r) for r in controls])
    projected = np.array([[int(r["E12"]), int(r["N12"])] for r in controls])
    scale = ((projected - vent) * vectors).sum(axis=0) / (vectors ** 2).sum(axis=0)
    for r in logs:
        k = r["SectionID"]
        if k == "SC007":
            assert k in archive
            continue
        heights = [round((1449 - int(y)) * 400 / (1449 - 25)) / 2 for y in r["contacts_y"].split()]
        # Preserve the scaled drawing separately from direct measurements.
        assert heights[0] == 0 and len(heights) == len(r["units"].split()) + 1
        assert [float(t) for t in r["cm"].split("+")] == list(np.diff(heights))
        assert parts[k] == r["adopted_units"].split() and statuses[k] == r["section_status"]
        assert sites[k]["Beds_cm"] == r["adopted_cm"]
        if k in {"SC006", "SC012", "SC039"}:
            values = [Decimal(v) for v in r["adopted_cm"].split("+")]
            assert parts[k][:5] == names
            assert sum(values) == Decimal(sites[k]["Thickness"])
            if k == "SC039":
                assert sum(values) == Decimal("10.5") and r["primary_cm_as_printed"] == "11"
            else:
                residual, units = {"SC006": (14, "B23+B34+UpperAsh"), "SC012": (2, "B23+B34+B45")}[k]
                assert parts[k][5:] == [units] and values[5:] == [residual]
                assert sum(values[:5]) + residual == Decimal(r["primary_cm_as_printed"])
        else:
            assert float(sites[k]["Limit_cm"]) == heights[-1]
            assert r["adopted_cm"] == (">" if k == "SC034" else "") + r["cm"]
        if r["E12"]:
            pos = ll.transform(int(r["E12"]), int(r["N12"]))
        else:
            vector = scale * offset(r)
            pos = ll.transform(*(vent + vector * (1000 * float(r["distance_km"]) / np.linalg.norm(vector))))
        assert (sites[k]["Lon"], sites[k]["Lat"]) == tuple(f"{v:.6f}" for v in pos)


def test_firiplaka_core_intervals_and_single_section_partition():
    """Replay the marine register, including the second cast, catcher and two pod horizons."""
    from io import StringIO
    import json

    root = data_directory()
    record = next(r for r in datasets() if r["slug"] == "milos-firiplaka")
    receipt = json.loads((root / record["audit"]).read_bytes())
    for path, digest in receipt["files"].items():
        assert sha256((root / path).read_bytes()).hexdigest() == digest, path

    def rows(path):
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    original = root / "sources/minoan/pangaea_937486.tsv"
    assert sha256(original.read_bytes()).hexdigest() == receipt["source_sha256"]["10.1594/PANGAEA.937486"]
    text = original.read_text(encoding="utf-8")
    source = list(csv.DictReader(StringIO(text[text.index("Event\t"):]), delimiter="\t"))
    ledger = {r["Event"]: r for r in rows((root / record["audit"]).parent / "stations.csv")}
    assert {r["Event"] for r in source} == ledger.keys()
    archive = {r["id"] for r in json.loads((root / record["archive_evidence"]).read_bytes())["sites"]}
    sites = {r["EvidenceID"]: r for r in rows(root / record["reported_file"])}
    assert len(archive) == 36 and len(sites) == 15 and not archive.intersection(sites)
    ash = sites["U1599A"]
    assert int(ash["Thickness"]) == 109 - 100 and "CA7 inferred" in ash["Reference"]
    assert (root / record["file"]).read_bytes() == fitting_bytes(root / record["reported_file"])
    layers = [r for r in source if "Firiplaka" in r["Eruption"]]
    assert len(layers) == len({r["Event"] for r in layers}) == 15
    for layer in layers:
        event = layer["Event"]
        entry = ledger[event]
        assert (entry["Lon"], entry["Lat"]) == (layer["Longitude"], layer["Latitude"])
        key = "P" + event.split("_")[1].zfill(4)
        if key in {"P46-1", "P53-1"}:
            assert key in archive and entry["decision"] == "occurrence_only"
            continue
        site = sites[key]
        assert (site["Site"], site["Lon"], site["Lat"]) == (layer["Station"], entry["Lon"], entry["Lat"])
        if key == "P02-2":
            assert layer["Thick [cm]"] == ">5.0" and not layer["Depth top [m]"] and not layer["Depth bot [m]"]
            assert site["Kind"] == "lower_limit" and site["Limit_cm"] == "5" and not site["Thickness"]
        else:
            cm = 100 * (Decimal(layer["Depth bot [m]"]) - Decimal(layer["Depth top [m]"]))
            assert cm == Decimal(layer["Thick [cm]"]) == Decimal(site["Thickness"]) > 0

    trident = sites["TR172-26"]
    np.testing.assert_allclose([float(trident[k]) for k in ("Lon", "Lat")],
                               [26 + 44.5 / 60, 36 + 0.8 / 60], atol=5e-9, rtol=0)
    assert Decimal(trident["Thickness"]) == Decimal("133.4") - Decimal("133.1")
    phases = rows(root / record["phases_file"])
    assert len(phases) == len(sites) and {p["SectionID"] for p in phases} == sites.keys()
    for p in phases:
        assert all(p[k] == v for k, v in sites[p["SectionID"]].items())
        assert p["Phases"] == "undifferentiated" and p["SequenceScope"] == "undifferentiated_distal"
        assert p["PhaseAttribution"] == "unknown"
        assert p["ThicknessCompleteness"] == ("minimum" if p["SectionID"] == "P02-2" else "complete")
    assert {p["SectionID"] for p in phases if p["SectionCompleteness"] == "partial"} == {"P07-1", "P02-2"}


def test_salak_only_placed_field_dots_supply_orange_tuff_thicknesses():
    """Join the two checked transcripts to one OT section per accepted mark."""
    import json

    root = data_directory()
    record = next(r for r in datasets() if r["slug"] == "salak-orange-tuff")
    audit = (root / record["audit"]).parent

    def rows(path):
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    marks = {r["candidate"]: r for r in rows(audit / "marks/localities.csv") if r["panel"] == "a"}
    positions = {r["candidate"]: r for r in rows(audit / "marks/positions.csv")}
    vent, = (r for r in rows(audit / "registration/features.csv")
             if (r["panel"], r["method"], r["feature"], r["part"]) == ("a", "terrain", "southwest-crater", "center"))
    archive = json.loads((root / record["archive_evidence"]).read_bytes())
    excluded = {r["id"] for r in archive["sites"]}
    assert excluded == {"A001", "A004", "A005", "A026", "A055"}
    assert marks["A046"]["decision"] == "unplaced"
    phases = rows(root / record["phases_file"])
    assert len(marks) == 108
    assert len(phases) == len({p["SectionID"] for p in phases}) == 102
    assert {p["SectionID"] for p in phases} == marks.keys() - excluded - {"A046"}
    assert (root / record["file"]).read_bytes() == fitting_bytes(root / record["reported_file"])
    for phase, row in zip(phases, rows(root / record["reported_file"]), strict=True):
        key = phase["SectionID"]
        assert row["EvidenceID"] == key and all(phase[k] == v for k, v in row.items())
        mark, place = marks[key], positions[key]
        assert (mark["symbol"], mark["quantity"], mark["unit"], place["role"]) == ("dot", "deposit", "cm", "mark")
        assert (row["Lon"], row["Lat"]) == (place["longitude"], place["latitude"])
        assert (row["Vent Lon"], row["Vent Lat"]) == (vent["longitude"], vent["latitude"])
        assert (phase["Phases"], phase["SequenceScope"], phase["PhaseAttribution"]) == ("OT", "single_phase", "certain")
        op = {"measurement": "", "lower_limit": ">", "upper_limit": "<"}[row["Kind"]]
        value = row["Limit_cm"] if op else row["Thickness"]
        assert Decimal(value) > 0 and not row["Thickness" if op else "Limit_cm"]
        assert mark["first"] == mark["review"] == mark["inscription"] == op + value
        assert phase["SectionCompleteness"] == ("partial" if op == ">" else "complete")
