"""Guard the source, likelihood, held-out and model-plot meanings of the four observations."""
import csv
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


@pytest.mark.parametrize("slug,minima,intervals,ceilings", [
    ("tambora", 4, 1, 1),
    ("vesuvius-pollena-472", 63, 2, 0),
])
def test_phase_translation_preserves_intervals_and_upper_limits(tmp_path, slug, minima, intervals, ceilings):
    """Check qualifiers without treating a companion as an independent all-event survey."""
    record = next(r for r in datasets() if r["slug"] == slug)
    source = data_directory() / record["phases_file"]
    translated = tmp_path / "components.csv"
    translated.write_bytes(fitting_bytes(source))
    with source.open(encoding="utf-8", newline="") as inp, translated.open(encoding="utf-8", newline="") as out:
        for before, after in zip(csv.DictReader(inp), csv.DictReader(out), strict=True):
            expected = {**before, MARKER: ""}
            if before["Kind"] == "lower_limit":
                expected.update(Kind="measurement", Thickness=before["Limit_cm"], Limit_cm="")
                expected[MARKER] = before["Limit_cm"]
            assert after == expected
    data, _ = audited_data(translated)
    assert data.reported_minimum.sum() == minima
    assert data.interval.sum() == intervals
    assert (data.censored & ~data.lower_censored).sum() == ceilings
    assert not (data.censored & data.reported_minimum).any()
    assert (data.reported_bounds().lower_censored & ~data.interval).sum() == minima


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
    assert set(rows) == {f"OL-{i:03}" for i in range(1, 147) if i not in {109, 141, 146}} | {
        "OL-W", "OL-S", "OL-E"}
    assert rows["OL-066"]["Lon"] == "35.88070000"
    assert rows["OL-068"]["Thickness"] == "8.7"
    assert rows["OL-122"]["Limit_cm"] == "2.7"
    assert rows["OL-W"]["Limit_cm"] == "51"
    assert (rows["OL-S"]["Lower_cm"], rows["OL-S"]["Upper_cm"]) == ("84", "85")
    assert rows["OL-E"]["Limit_cm"] == "1"
    with (data_directory() / record["phases_file"]).open(newline="", encoding="utf-8") as f:
        phases = {p["EvidenceID"]: p for p in csv.DictReader(f)}
    assert len(phases) == 431
    assert {p["SectionID"] for p in phases.values()} == rows.keys()
    assert phases["OL-E"]["Phases"] == "Opening"
    assert phases["OL-S"]["SequenceScope"] == "cumulative_all"
    assert phases["OL-013-B03"]["Limit_cm"] == "1.4"
    assert phases["OL-112-B02"]["Upper_cm"] == "0.7"
    assert all(p["PhaseAttribution"] == "unknown" for p in phases.values()
               if p["SequenceScope"] == "phase_subset")
    west = [p for p in phases.values() if p["SectionID"] == "OL-W"]
    assert len(west) == 8 and sum(Decimal(p["Thickness"]) for p in west) == 51


def test_corbetti_station_crosswalk_and_original_qualifiers():
    from benchmarks.minimum_fit_inputs import verify_direct_sections
    from src.empirical_isopach.core.phases import read_phases

    record = next(r for r in datasets() if r["slug"] == "corbetti-wkyp")
    root = data_directory()
    verify_direct_sections(record)
    phase = read_phases(root / record["phases_file"])
    assert len(phase.readings) == 44
    assert sum(r.scope == "undifferentiated_distal" for r in phase.readings) == 6
    assert verify(record) == 8

    with (root / record["reported_file"]).open() as stream:
        rows = {r["EvidenceID"]: r for r in csv.DictReader(stream)}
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
    assert len(native) == 81 and len(rows) == 83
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
    assert len(table.readings) == 85
    assert {r.phases for r in table.readings if r.section == "WSW"} == {"A", "B", "M"}
    assert {r.phases for r in table.readings if r.section == "MP"} == {"P"}
    assert sum(r.scope == "phase_subset" for r in table.readings) == 47
    assert sum(r.scope == "undifferentiated_distal" for r in table.readings) == 34
    op = design(table, ["P", "A", "B", "M", "T"], undifferentiated_as_total=False)
    assert len(op.operators) == 51 and len(op.unresolved) == 34
