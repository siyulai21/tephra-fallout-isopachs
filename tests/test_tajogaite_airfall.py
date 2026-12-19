"""Source-to-row checks for the La Palma 2021 fallout field."""
import base64
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import gzip
from hashlib import sha256
import io
import json
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks import tajogaite_airfall as audit
from benchmarks import tajogaite_corazoncillo as corazoncillo
from benchmarks import tajogaite_forest as forest
from benchmarks import tajogaite_idw as idw
from benchmarks import tajogaite_panels as panels
from benchmarks import tajogaite_partition as partition
from benchmarks import tajogaite_placement as placement
from benchmarks import tajogaite_plates as plates
from benchmarks import tajogaite_profiles as profiles
from benchmarks import tajogaite_profiles_map as profiles_map
from benchmarks import tajogaite_ranges as ranges
from benchmarks import tajogaite_recording as recording
from benchmarks import tajogaite_romero as romero
from benchmarks import tajogaite_sensitivity as sensitivity
from benchmarks import tajogaite_shoreline as shore
from benchmarks.european_airfall import read_csv
from benchmarks.tajogaite_partition import annulus, interpolate
from benchmarks.tajogaite_sources import IGN_HASH
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.visualization.deposit_field import PolarField


def table(name, key="id"):
    rows = read_csv(audit.AUDIT / f"{name}.csv")
    keyed = {r[key]: r for r in rows}
    assert len(keyed) == len(rows)
    return keyed


def indexed(rows):
    return {r["EvidenceID"]: r for r in rows}


def test_offline_field_replay_and_archive_identity():
    files = audit.build()
    for path, output in files.items():
        assert output == path.read_bytes(), path
    provenance = json.loads(files[audit.AUDIT / "provenance.json"])
    assert provenance["rows_reviewed"] == len(table("localities")) == 584
    assert provenance["rows_fitted"] == provenance["distinct_fitted_coordinates"] == 282
    assert provenance["reported_events"] == {"measurement": 262, "lower_limit": 20}
    assert sha256(files[audit.REPORTED]).hexdigest() == provenance["cases"]["principal"]["sha256"]
    assert sha256(files[audit.FITTING]).hexdigest() == provenance["fitting_sha256"]
    assert fitting_bytes(audit.REPORTED) == files[audit.FITTING]
    archive = json.loads(files[audit.AUDIT / "archive-sites.json"])["sites"]
    assert Counter(r["reading"] for r in archive) == {
        "inspected_no_bed": 151, "occurrence_only": 38, "unclear_thickness": 29,
    }
    assert len({r["id"] for r in archive}) == provenance["archive_records"] == 218
    assert not {r["id"] for r in archive}.intersection(indexed(read_csv(audit.REPORTED)))


def test_raw_vector_qualifiers_duplicates_and_units():
    records = list(audit.shatto_features())
    assert len(records) == 481
    assert len({r[1:3] for r in records}) == 474
    rows = table("localities")
    accepted = indexed(read_csv(audit.REPORTED))
    assert sum(r[6] == "0" for r in records) == 154
    assert records[247][-2:] == ("45?", "*" * 24)
    assert rows["S248"]["related_id"] == "S321"
    assert accepted["S321"]["Thickness"] == "45"
    assert rows["S254"]["source_value_cm"] == "163"
    assert not {"S248", "S254", "S166", "S167", "S403", "S404", "S405"} & accepted.keys()
    assert not {"S183", "S186", "S197", "S211"} & accepted.keys()
    assert all(rows[k]["reading"] == "unclear_thickness" for k in ("S186", "S197", "S254"))
    assert [accepted[k]["Thickness"] for k in ("S146", "S398", "S399", "S402")] == ["0.5", "23", "22", "86"]
    field_values = [float(r["Thickness"]) for k, r in accepted.items() if k.startswith("S")]
    assert (len(field_values), min(field_values), max(field_values)) == (253, .1, 140)
    for fid, _, _, _, lon, lat, depth, _ in records:
        row = rows[f"S{fid:03}"]
        assert (row["longitude"], row["latitude"], row["source_value_cm"]) == (lon, lat, depth)
        if fid > 415:
            assert not row["kind"] and not row["reading"]
        elif row["kind"]:
            assert row["kind"] == "measurement" and accepted[row["id"]]["Thickness"] == depth
    diagnostics = json.loads((audit.AUDIT / "diagnostics.json").read_text())
    assert diagnostics["numeric_pairs"] == diagnostics["dbf_numeric_matches"] == 480
    assert diagnostics["sampled_rmse_cm"] == pytest.approx(.331092)
    assert diagnostics["sse_fraction_at_conflicts"] == pytest.approx(.724554)
    assert diagnostics["drone_below_300"] == 40 and diagnostics["drone_below_150"] == 12


def test_lower_components_and_fitting_policy():
    logs = table("romero-components")
    assert list(logs) == [f"R{i:02}" for i in range(3, 24)]
    source = indexed(read_csv(audit.REPORTED))
    fit = indexed(read_csv(audit.FITTING))
    assert not logs["R10"]["LATITUDE N"].endswith("'")
    assert logs["R10"]["latitude"] == "28.62008333"
    assert logs["R13"]["longitude"] == "-17.87818333"
    assert logs["R13"]["sum_cm"] == "70"
    assert logs["R08"]["sum_cm"] == "19.5"
    for site, r in logs.items():
        thickness = sum(Decimal(r[c]) for c in ("LU1.1-1.2", "LU1.3-1.5", "LU1.6", "LU2.1-2.4"))
        assert Decimal(r["sum_cm"]) == thickness
        if site == "R05":
            assert site not in source and thickness == Decimal("4.3")
            continue
        assert source[site]["Kind"] == "lower_limit" and not source[site]["Thickness"]
        assert source[site]["Limit_cm"] == fit[site]["Reported_lower_limit_cm"] == fit[site]["Thickness"]
        assert Decimal(source[site]["Limit_cm"]) == thickness
        assert fit[site]["Kind"] == "measurement" and not fit[site]["Limit_cm"]
    for bad in ("-17° 35.000", "17° 60.00'", "18° 35.00'", "17.50°", "17° 35.0' W"):
        with pytest.raises(ValueError):
            audit.minutes(bad, 17)


def test_section_crosswalk_reference_and_independent_positions():
    checks = table("outcrop-registration", "map_label")
    assert Counter(r["panel"] for r in checks.values()) == {"main": 35, "c": 23}
    for panel, n, error in (("main", 14, 6.9), ("c", 13, 3.2)):
        distances = [float(r["independent_error_m"]) for r in checks.values()
                     if r["panel"] == panel and r["independent_error_m"]]
        assert len(distances) == n and max(distances) == error
    readings = {k: v["Thickness"] for k, v in indexed(read_csv(audit.REPORTED)).items() if k.startswith("LP")}
    assert readings == {"LP24": "6", "LP26": "54", "LP27": "190", "LP31": "12", "LP34": "64",
                        "LP35": "182", "LP42": "0.6", "LP45": "4.5", "LP55": "2"}
    ticks = {k for k in readings if not checks[k]["independent_error_m"]}
    assert ticks == {"LP31", "LP42", "LP55"}
    assert max(float(checks[k]["fig4_difference_m"]) for k in ticks) <= 35
    assert checks["LP35"]["control"] != "inset"
    gsd = table("grain-size-records", "row")
    assert len(gsd) == 154 and len({r["site"] for r in gsd.values()}) == 33
    mapped = set(checks) | {r["site"] for r in gsd.values()}
    assert len(mapped) == 64
    rows = table("localities")
    for old, fresh in (("LP38", "LP2"), ("LP40", "LP16"), ("LP49", "LP10")):
        assert rows[old]["related_id"] == fresh and rows[fresh]["related_id"] == old
        assert not rows[old]["reading"] and rows[fresh]["reading"] == "occurrence_only"
    assert rows["SN"]["related_id"] == "LP35" and rows["SN"]["source_value_cm"] == "147"
    assert rows["LJ"]["related_id"] == "R08"
    assert not any(rows[k]["kind"] for k in ("SN", "LJ", "PORT", "TERRACE", "MANCHAS"))
    fits = json.loads((audit.AUDIT / "diagnostics.json").read_text())["origin_fits"]
    assert len(fits) == 4 and fits[0]["scale_m"] == 5
    assert max(audit.GEOD.inv(*audit.VENT, r["longitude"], r["latitude"])[2] for r in fits) < 10
    vents = read_csv(audit.SRC / "emsr546-vents.csv")
    assert len(vents) == 11
    nearest = min(audit.GEOD.inv(*audit.VENT, float(r["longitude"]), float(r["latitude"]))[2] for r in vents)
    assert 60 < nearest < 63


def test_shoreline_footprints_and_proximity():
    assert sha256(shore.geometry()).hexdigest() == IGN_HASH
    assert gzip.decompress(shore.MASK.read_bytes()) == shore.geometry()
    cells = table("shatto-points")
    assert all(r["inside_ign"] == "1" and r["inside_emsr546"] == "0" for r in cells.values())
    offshore = {k for k, r in cells.items() if float(r["outside_gshhg_m"]) > 0}
    assert offshore == {"S016", "S031", "S032", "S208", "S209", "S336", "S341"}
    assert min(float(cells[k]["glo30_m"]) for k in offshore) > 0
    assert [k for k, r in cells.items() if r["worldcover_2021"] == "80"] == ["S025"]
    geography = table("placement")
    accepted = indexed(read_csv(audit.REPORTED))
    assert len(geography) == 579
    assert all(geography[k]["ign_land"] == "1" and float(geography[k]["flow63_m"]) > 0 for k in accepted)
    assert float(geography["LP35"]["flow63_m"]) == 10.6
    assert all(float(geography["R05"][f"flow{m}_m"]) < -160 for m in (13, 18, 63))
    assert float(geography["S248"]["separation_m"]) == 4.
    assert min(float(geography[k]["distance_m"]) for k in accepted) == 338.7
    for path, raw in placement.build().items():
        assert path.read_bytes() == raw
    built = {k for k, r in table("buildings").items() if int(r["inside_footprint"])}
    assert built == set(placement.IMAGES)
    assert built & accepted.keys() == {"S003", "S025", "S074", "S083"}


def test_footprint_nodata_area_and_volume_units():
    stats = json.loads((audit.SRC / "idw-footprint.json").read_text())
    masks = stats["masks"]
    valid = masks["valid"]
    assert stats["crs"] == "EPSG:32628" and stats["nodata"] < -1e38
    assert valid["projected_m2"] == valid["cells"] * 4 == 706936912
    assert masks["positive"]["cells"] < valid["cells"] < stats["rows"] * stats["columns"]
    assert valid["projected_m3"] == masks["positive"]["projected_m3"] == 28106840.008
    for layer in ("ign", "gshhg", "emsr546"):
        for key in ("projected_m2", "cells", "projected_m3"):
            left = masks["inside_" + layer][key] + masks["outside_" + layer][key]
            assert left == pytest.approx(valid[key], rel=1e-10)
    assert valid["estimated_m3"] == 28074848 and masks["inside_emsr546"]["estimated_m3"] == 7083007
    assert 0 < stats["deltas"]["of_which_idw_valid_m2"] < stats["deltas"]["of_which_inside_ign_m2"]


def test_sensitivity_input_hashes_differences_and_policy():
    base = indexed(read_csv(audit.REPORTED))
    variants, design = audit.sensitivity_inputs(audit.REPORTED.read_bytes())
    assert json.loads((audit.AUDIT / "sensitivity-design.json").read_text()) == design
    assert {name: data["n"] for name, data in design.items()} == {
        "without-early": 262, "without-outcrops": 273, "without-lp35": 281,
        "lp35-san-nicolas": 282, "without-map-positions": 279, "with-s254": 283,
        "without-built-positions": 278,
    }
    for key, pair in variants.items():
        for role, payload in pair.items():
            assert sha256(payload).hexdigest() == design[key][role[:-4] + "_sha256"]
        raw, fitted = [indexed(csv.DictReader(io.StringIO(pair[role + ".csv"].decode())))
                       for role in ("reported", "fitting")]
        assert len(raw) == len(fitted) == design[key]["n"]
        assert raw.keys() - base.keys() == set(design[key]["added_ids"])
        assert base.keys() - raw.keys() == set(design[key]["omitted_ids"])
        altered = {k for k in raw.keys() & base.keys() if raw[k] != base[k]}
        assert altered == ({"LP35"} if key == "lp35-san-nicolas" else set())
        assert all(r["Kind"] == "measurement" and float(r["Thickness"]) > 0 for r in fitted.values())
        if altered:
            assert raw["LP35"]["Thickness"] == "147" and raw["LP35"]["Lon"] == base["LP35"]["Lon"]
        if key == "with-s254":
            assert raw["S254"]["Thickness"] == "163"


def test_matched_grid_periodic_interpolation_and_exact_area():
    radius = np.array([0., .25, 3., 12., 40.])
    theta = np.linspace(-np.pi, 2 * np.pi, 135)
    r = np.linspace(0, 39.99, len(theta))
    const = PolarField(radius, np.full((5, 9), np.log10(2.)), 1.003)
    assert annulus(const, .1, 4.) == pytest.approx(2e-5 * np.pi * (4**2 - .1**2), rel=1e-12)
    field = PolarField(radius, np.random.default_rng(10).normal(size=(5, 9)), 1.002)
    field.log10_cm[0] = 0.  # The vent has one value for all approach directions.
    for phase in (0., .5):
        angle = theta - phase * 2*np.pi/9.
        target = 10.**field.at_xy(r * np.sin(angle) * field.axis, r * np.cos(angle) / field.axis)
        np.testing.assert_allclose(interpolate(field, r, theta, phase), target, rtol=1e-11)


def test_specimen_workbook_redaction_and_identity():
    path = audit.SRC / "bonadonna-gsd.xlsx"
    manifest = json.loads((audit.SRC / "bonadonna-gsd-changes.json").read_text())
    assert manifest["upstream_sha256"] == "328af7a3f846ec650ea0317d837fdfc6fbccd860606bae059fa199bdc60656dc"
    assert manifest["copy_sha256"] == sha256(path.read_bytes()).hexdigest()
    with ZipFile(path) as archive:
        assert "xl/workbook.xml" in archive.namelist() and b"absPath" not in archive.read("xl/workbook.xml")
        assert sum(k.startswith("xl/worksheets/sheet") for k in archive.namelist()) == 14
        hashes = {k: sha256(archive.read(k)).hexdigest() for k in archive.namelist()}
        assert hashes == manifest["uncompressed_member_sha256"]


def test_station_recording_and_interpolation_replay():
    for outputs in (recording.build(), idw.build(None)):
        for path, raw in outputs.items():
            assert path.read_bytes() == raw, path
    records = table("shatto-recording", "first")
    assert sum(int(r["records"]) for r in records.values()) == 481
    assert sum(int(r["nonzero_z"]) for r in records.values()) == len(table("shatto-relief")) == 59
    assert float(records["S317"]["z_minus_glo_min"]) > 1000
    assert float(records["S347"]["z_minus_glo_max"]) < -90
    results = json.loads(idw.SUMMARY.read_text())
    detail = results["station_cells"]["S296_precision_test"]
    a, b = detail["unrounded_minus_source_ulp"]
    assert -.51 < a < -.5 < b < -.47
    support = results["projected_support"]
    fine = [r for key, r in support.items() if key.endswith("_32m")]
    assert sum(r["pixels"] for r in fine) == 1380709
    assert all(11320000 < r["dsm_contribution_m3"] < 11330000 for r in fine)


def test_independent_inverse_distance_checks():
    """Recalculate directly from all squared distances to the source vector.

    No spatial index or shared neighbour selection. Retain one contribution
    per distinct coordinate. Check the 86 pixels influenced by S248 as well
    as the remaining values and all 1,896 held-out predictions.
    """
    raw = defaultdict(list)
    for fid, x, y, _, _, _, _, numeric in audit.shatto_features():
        if numeric == "*" * 24:
            assert fid == 248
            numeric = 0.
        raw[x, y].append((f"S{fid:03}", float(numeric)))
    coords = np.array(list(raw))
    labels = [group[0][0] for group in raw.values()]
    depths = np.array([sum(x[1] for x in group) / len(group) for group in raw.values()])
    assert len(depths) == 474
    s248 = labels.index("S248")
    assert depths[s248] == 0.

    def direct(points, omit_radius=None):
        square = sum((coords[:, i] - points[:, i, None])**2 for i in (0, 1))
        if omit_radius is not None:
            square[square <= omit_radius**2] = np.inf
        idx = np.argsort(square, axis=1)[:, :15]
        d2 = np.take_along_axis(square, idx, axis=1)
        assert d2.min() > 0 and d2.max() <= 12161.79**2
        w = 1. / d2
        normalizer = w.sum(axis=1)
        field = (w * depths[idx]).sum(axis=1) / normalizer
        alt = field + 45 * (w * (idx == s248)).sum(axis=1) / normalizer
        return field, alt

    grid = json.loads((audit.SRC / "idw-footprint.json").read_text())
    x0, dx, _, y0, _, dy = grid["geotransform"]
    cells = np.loadtxt(idw.PIXELS, delimiter=",", skiprows=1)
    xy = np.column_stack((x0 + dx*(cells[:, 1]+.5), y0 + dy*(cells[:, 0]+.5)))
    expected = cells[:, 2].astype(np.float32)
    assert len(expected) == 21577 and len(np.unique(xy, axis=0)) == len(expected)
    values, alternate = np.hstack([direct(xy[a:a+256]) for a in range(0, len(xy), 256)])
    np.testing.assert_array_equal(values.astype(np.float32), expected)
    assert (alternate.astype(np.float32) != expected).sum() == 86
    holdouts = table("idw-location-holdouts", "first_id")
    assert len(holdouts) == 474
    for radius in (0, 5, 100, 500):
        withheld = direct(coords, radius)[0]
        reported = [float(holdouts[k][f"estimate_cm_{radius}m"]) for k in labels]
        np.testing.assert_allclose(withheld, reported, atol=5e-7, rtol=0.)


@pytest.mark.parametrize("name", ["G", "I"])
def test_romero_registration_uses_stable_ground_derivatives(name):
    panel = romero.PANELS[name]
    published = json.loads((audit.AUDIT / "romero-registration.json").read_bytes())[name]["utm_parameters"]
    for step in (10., 50., 250., 1000.):
        fit = romero.coefficients(panel, step=step)
        np.testing.assert_array_equal(fit, published)
    # Check the fitted projection against a separate two-sided perturbation
    # of the four UTM parameters, including both scale derivatives.
    direction = np.array([1., -2., 0.003, -.001])
    ticks = panel["ticks"]
    observed = (romero.residual(fit+direction, ticks) - romero.residual(fit-direction, ticks))/2.
    expected = romero.tick_jacobian(fit, ticks, 100.) @ direction
    np.testing.assert_allclose(observed, expected, rtol=0., atol=1e-7)
    with pytest.raises(ValueError, match="Rank-deficient"):
        romero.coefficients(dict(panel, ticks=ticks[:1]*4))


def test_plot_crosswalk_and_public_plates():
    for outputs in (forest.build(), romero.build(), plates.published(), panels.build()):
        for path, raw in outputs.items():
            assert path.read_bytes() == raw, path
    assert len(table("romero-symbols")) == 91
    assert len(table("romero-matches")) == len(table("romero-neighbours")) == 21
    assert len(table("medina-plots")) == 6
    links = json.loads((audit.AUDIT / "guerrero-linkage.json").read_text())
    assert set(links["proposed_matches"]) < set(links["integer_utm_block"])
    assert len(links["plot_order"]) == len(set(links["proposed_matches"])) == 8
    assert max(map(abs, links["m03_origin_residual_m"])) < 50.
    for name, figure, source in (("romero", "fig6", "romero-symbols"), ("medina", "fig1", "medina-plots")):
        diagram = audit.AUDIT / "figures" / (name + "-cards.svg")
        root = ET.parse(diagram)
        ids = [x.attrib["id"] for x in root.iter() if "id" in x.attrib]
        assert len(ids) == len(set(ids))
        all_text = " ".join(root.getroot().itertext())
        assert all(key in all_text for key in table(source))
        image, = root.findall(".//{http://www.w3.org/2000/svg}image")
        encoded = image.attrib["{http://www.w3.org/1999/xlink}href"]
        assert encoded.startswith("data:image/jpeg;base64,")
        assert base64.b64decode(encoded.split(",")[1], validate=True) == (
            diagram.parent / f"{name}-{figure}.jpg").read_bytes()
        assert diagram.with_suffix(".jpg").read_bytes().startswith(b"\xff\xd8")


def test_later_sampling_and_first_opening_vent():
    for path, raw in ranges.build().items():
        assert raw == path.read_bytes(), path
    summary = json.loads((audit.AUDIT / "ruggieri-ranges.json").read_text())
    assert summary["first_to_emsr546_m"]["3"] == 22.7
    assert summary["distance_m"] == 468.9 and summary["bearing_from_effective"] == 305.3
    assert summary["first_median_abs_residual_m"] < 6 < 340 < summary["effective_median_abs_residual_m"]
    samples = table("ruggieri-samples")
    assert len(samples) == 19
    assert len({(r["latitude"], r["longitude"]) for r in samples.values()}) == 14
    assert samples["PDG-18"]["shared_coordinate"] == "PDG-04"
    assert samples["PDG-18"]["source"] == "container" and float(samples["PDG-18"]["effective_m"]) > 23000
    with pytest.raises(ValueError):
        ranges.position("60:00", "21:38")
    profiles = json.loads(profiles_map.RESULT.read_text())
    profiles_map.verify(profiles)
    assert max(r["range_m"] for r in profiles["TERRACE"]["checks"]) < 770.
    assert min(r["range_m"] for r in profiles["MANCHAS"]["checks"]) > 3000.


def test_later_sections_and_roof_disagreements():
    for path, raw in corazoncillo.build().items():
        assert raw == path.read_bytes(), path
    sections = json.loads(corazoncillo.OUTPUT.read_text())
    readings = sections["section_readings"]
    assert [r["approximate_cm"] for r in readings.values()] == [73.7, 69.5, 58.9]
    for name, row in readings.items():
        assert row["last_ink_cm"][0] < row["approximate_cm"] < row["last_ink_cm"][1]
        assert not table("localities")[name]["kind"]
    assert sections["dslp6_component_sum_cm"] == [61., 62.]
    assert sections["properties"]["DSLP-6"]["reported_cm"] == "58"
    assert sections["properties"]["DSLP-6"]["separations_m"]["LP75"] < 4.
    assert sections["properties"]["DSLP-8"]["separations_m"]["LP68"] < 4.5
    assert all(r["predicted_lp75_m"] < 4 < 18 < r["alternative_lp17_m"] for r in sections["location_checks"])
    check = json.loads(corazoncillo.VIEW.read_text())
    assert check["fitting_sha256"] == sha256(audit.FITTING.read_bytes()).hexdigest()
    assert check["inventory_sha256"] == sha256((audit.AUDIT / "archive-sites.json").read_bytes()).hexdigest()
    for code, comparison in check["checks"].items():
        actual = sections["source_interpolation"][code]
        assert actual["recovered_cm"] == comparison["centre_cm"]
        assert all(comparison[k] == actual[k] for k in ("idw_row_0", "idw_col_0"))
        assert comparison["q025_50_975_primary_cm"][-1] < readings[code]["approximate_cm"] < comparison["min_22m_cm"]
        assert actual["dsm_neighbours"] == sum(int(k[1:]) > 415 for k in actual["neighbour_ids"])
        assert actual["refilled_without_dsm_cm"] < actual["recovered_cm"]


def test_saved_perturbations_and_profile_disclosure(published_artifacts):
    source = audit.AUDIT / "wrapped-sensitivity.csv"
    sensitivity.run(source, partition.DEFAULT, verify=True)
    results = table("wrapped-sensitivity", "scenario")
    assert len(results) == 8
    base = float(results["principal"]["median_map_km3"])
    assert .14 < base < .141
    assert max(abs(float(r["median_map_km3"])/base-1) for r in results.values()) < .063
    assert all(float(r[key+"_0.1cm_last_km"]) == 75. for r in results.values() for key in sensitivity.RAYS)
    summaries = read_csv(audit.AUDIT / "wrapped-profiles.csv")
    closest = {r["design"]: r for r in summaries if r["series"] == "totals" and r["range_km"] == "0–1"}
    for design in ("all-site", "geographic"):
        assert closest[design]["n"] == closest[design]["primary_lt_read"] == "14"
    screen = table("wrapped-zeros", "range_km")["all"]
    assert int(screen["n"]) == 151 and float(screen["min_cm"]) > .4
    assert (int(screen["ge_0.5cm"]), int(screen["ge_1cm"])) == (120, 12)
    if partition.DEFAULT.is_dir():
        for path, raw in profiles.build(partition.DEFAULT).items():
            assert path.read_bytes() == raw, path


def test_common_support_full_projection_and_outer_tail(published_artifacts):
    summary = json.loads((audit.AUDIT / "common-footprint.json").read_text())
    partition.verify(summary)
    rows = summary["masks"]
    matched = rows["common"]
    assert matched["projected_m2"] == matched["cells"]*4 == 706556288
    assert matched["ground_m2"] == pytest.approx(705761680.29)
    assert matched["idw_ground_m3"] > 2*matched["median_ground_m3"] > 2e7
    assert abs(matched["refinement_ground_m3"]/matched["median_ground_m3"]-1.) < .0002
    assert rows["common_disk"]["median_ground_m3"] < rows["common_disk"]["idw_ground_m3"] / 9
    assert rows["common_flow"]["idw_ground_m3"] > 7e6
    assert "idw_ground_m3" not in rows["ign_nodata"] and "idw_ground_m3" not in rows["ign"]
    levels = {r["level_cm"]: r for r in summary["contours"]}
    assert sorted(levels) == [1, 5, 10, 20, 50, 100, 200]
    assert levels[50]["median_km2"] == 0 < levels[50]["published_km2"]
    assert levels[1]["published_km2"] < levels[1]["common_median_km2"] < levels[1]["median_km2"]
    earth = summary["earth"]
    outer = sum(r["median_m3"] for r in earth["annuli"] if r["from_km"] >= 20.999845)
    assert earth["direct_quadrature_passed"] and .865 < outer/earth["grid_m3"] < .866
    assert abs(earth["grid_m3"]/earth["direct_quadrature_m3"]-1) < .0004
    assert summary["sources_sha256"]["posterior.npz"] == table(
        "wrapped-sensitivity", "scenario")["principal"]["principal_packet_sha256"]
    if partition.DEFAULT.is_dir():
        _, hashes, _ = partition.signed(partition.DEFAULT)
        assert hashes == summary["sources_sha256"]


def test_profile_counts_use_geodesic_before_rounding():
    rows = table("localities")
    accepted = indexed(read_csv(audit.REPORTED))
    distances = {k: audit.GEOD.inv(*audit.VENT, float(r["longitude"]), float(r["latitude"]))[2]
                 for k, r in rows.items() if k in accepted and r["kind"] == "measurement"}
    assert 2999.975 < distances["S318"] < 2999.98
    counts = Counter(profiles.by_distance(v) for v in distances.values())
    assert counts == {"0–1": 14, "1–3": 99, "3–10": 126, "10+": 23}
    for row in read_csv(audit.AUDIT / "wrapped-profiles.csv"):
        if row["series"] == "totals" and row["range_km"] != "all" and row["design"] != "distal":
            assert counts[row["range_km"]] == int(row["n"])
