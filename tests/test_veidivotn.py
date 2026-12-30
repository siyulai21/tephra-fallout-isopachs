"""Protect the V1477 field units, spatial contrasts and integration geometry."""
import json

import numpy as np
import pytest

from benchmarks import veidivotn as field
from benchmarks import veidivotn_bands as bands
from benchmarks import veidivotn_sensitivity as study


def test_v1477_support_and_inventory():
    raw = field.read_csv(field.SOURCE)
    payload = field.build(raw)
    for path, contents in payload.items():
        assert contents == path.read_bytes()
    assert field.VENT == (-18.811, 64.118)
    report = json.loads(payload[field.AUDIT / "provenance.json"])
    assert report["distance_check"]["caption_offset_km"] == pytest.approx(.462, abs=.001)
    assert report["distance_check"]["proximal_shift_km"] == pytest.approx(.675, abs=.001)
    inventory = json.loads(payload[field.AUDIT / "archive-sites.json"])
    withheld = {s["id"]: s["reading"] for s in inventory["sites"]}
    assert withheld == {"V1477-06": "unclear_thickness", "H16-C135": "inspected_no_bed",
                        "H16-020808": "inspected_no_bed", "H16-160708": "attribution_uncertain",
                        "B21-KMK": "unclear_thickness"}
    reported = {r["EvidenceID"]: r for r in field.read_csv(field.REPORTED)}
    assert set(reported).isdisjoint(withheld)
    picks = field.read_csv(field.PLATE)
    assert len(picks) == len({m["id"] for m in picks}) == 183
    assert len(reported) == 156
    roster = field.read_csv(field.AUDIT / "localities.csv")
    assert len(roster) == report["rows_reviewed"] == 231
    assert {r["accepted_id"]: r["reference"] for r in roster if r["accepted_id"]} == {
        key: site["Reference"] for key, site in reported.items()}
    assert {k for k in reported if k.startswith("JB81-")} == {m["id"] for m in picks if m["accepted_cm"]}
    assert reported["JB81-094"]["Thickness"] == reported["JB81-096"]["Thickness"] == "12"
    assert reported["JB81-156"]["Thickness"] == "6.4"
    assert (reported["JB81-063"]["Kind"], reported["JB81-063"]["Limit_cm"]) == ("lower_limit", "3")
    assert reported.keys().isdisjoint({"JB81-006", "JB81-128", "JB81-147", "JB81-174"})
    assert [r["Limit_cm"] for r in reported.values() if r["Kind"] == "lower_limit"] == [
        "192", "46", "56", "55", "17.50", "3"]
    assert [r["Limit_cm"] for r in reported.values() if r["Kind"] == "upper_limit"] == ["0.7", "2"]
    assert (reported["B21-SD"]["Lower_cm"], reported["B21-SD"]["Upper_cm"]) == ("6", "7")
    assert float(reported["B21-RV"]["Lon"]) == pytest.approx(-16 - 3.245/60, abs=1e-8)
    raw[5]["thickness_cm"] = ">250"
    with pytest.raises(ValueError, match="edition"):
        field.build(raw)


def test_site_6_and_coverage_changes():
    data, meta = study.inputs("principal")
    assert meta["input_sha256"] == study.INPUT
    assert data.reported_minimum.sum() == 5
    for name, value in (("literal", 2.5), ("metres", 250.)):
        for prefix, size in (("", 44), ("survey-", 36)):
            sites, _ = study.inputs(prefix + name)
            assert len(sites.xy) == size
            # Canonical model order differs from field order. Section 6 is CSV line 7.
            (i,) = np.flatnonzero(sites.row_ids == 7)
            assert sites.reported_minimum[i]
            assert np.exp(sites.log_value[i]) == pytest.approx(value)
    assert not study.inputs("omit-tops")[0].reported_minimum.any()
    assert len(study.inputs("survey")[0].xy) == 35
    for name in ("northeast", "southwest"):
        shifted, info = study.inputs(name)
        assert field.GEOD.inv(*field.VENT, *info["vent_lonlat"])[2] == pytest.approx(7000.)
        np.testing.assert_array_equal(shifted.log_value[np.argsort(shifted.row_ids)],
                                      data.log_value[np.argsort(data.row_ids)])


def test_all_crossings_contribute_to_footprint():
    # A disk to r=1.5 on one ray, a detached annulus from r=1.5 to 2.5 on another.
    y = np.array([[1., -1.], [-1., 1.], [-1., -1.]])
    assert study.footprint([1., 2., 3.], y, 1.) == pytest.approx(np.pi*(1.5**2 + 2.5**2 - 1.5**2)/2)
    assert study.footprint([1., 2., 3.], y, 10.) == 0
    with pytest.raises(ValueError, match="outermost"):
        study.footprint([1., 2., 3.], -y, 1.)


def test_monotone_area_rectangles_and_constant_patches():
    # An 8 cm uniform patch over 2 km² and one 3 cm patch over 1 km².
    levels = np.array([2., 4., 6.])
    vols = bands.increments(np.array([8., 3.]), np.array([2., 1.]), levels)
    np.testing.assert_allclose(vols * 1.e5, [6., 5., 4., 4.])
    lo, hi = bands.limits(np.array([3., 2., 1.]), levels)
    assert lo[0] < vols[1] < hi[0]
    assert bands.decision([.6, .7], 1., 2.) == "below"
    assert bands.decision([2.4, 2.5], 1., 2.) == "above"
    assert bands.decision([.4, .8], 1., 2.) == "unresolved"
    with pytest.raises(ValueError, match="ordering"):
        bands.limits(np.array([3., 4., 1.]), levels)


def test_map_comparison_withholds_each_proposed_match():
    sections = field.read_csv(field.SOURCE)
    checks = field.read_csv(field.AUDIT / "figure-check.csv")
    xy = np.array([[float(r["x_px"] or "nan"), float(r["y_px"] or "nan")] for r in checks])
    stations = np.array([[1., float(r["latitude"]), float(r["longitude"])] for r in sections])
    panels = np.array([r["panel"] for r in checks])
    conflicts = set()
    for i, (source, row) in enumerate(zip(sections, checks, strict=True)):
        assert row["section"] == source["section"]
        assert row["table_cm"] == source["thickness_cm"]
        seen = np.isfinite(xy[:, 0]) & (panels == panels[i])
        train = seen & (np.arange(len(xy)) != i)
        predicted = stations[i] @ np.linalg.lstsq(stations[train], xy[train], rcond=None)[0]
        delta = np.linalg.norm(xy - predicted, axis=1)
        order = np.argsort(np.where(seen, delta, np.inf))
        assert order[0] + 1 == int(row["nearest_section"])
        np.testing.assert_allclose(delta[order[:2]], [float(row["distance_px"]), float(row["second_px"])],
                                   atol=.05001)
        if not seen[i]:
            assert i + 1 == 15
            continue
        assert order[0] == i
        if row["table_cm"].startswith(">"):
            continue  # An unqualified label cannot resolve a strict minimum.
        a, b = (list(map(float, row[k].split("-"))) for k in ("table_cm", "candidate_label"))
        if max(min(a), min(b)) > min(max(a), max(b)):
            conflicts.add(f"V1477-{i+1:02d}")
    assert conflicts == study.OMIT["omit-map-conflicts"]


def test_released_comparisons_match_the_input_and_area_tables():
    for folder in (field.AUDIT, field.AUDIT / "inferred"):
        runs = field.read_csv(folder / "sensitivity.csv")
        assert [r["run"] for r in runs] == list(study.CASES)
        assert all(r["regional_pass"] == "True" and r["mode"] == "crosswind-polar" for r in runs)
        sites = field.read_csv(folder / "site-checks.csv")
        assert [(r["run"], r["id"]) for r in sites] == [
            (name, site) for name in ("principal", "survey") for site in study.TESTS]
        for r in sites:
            assert 0 < float(r["q25_cm"]) <= float(r["median_cm"]) <= float(r["q75_cm"])
        for r in runs:
            for key in ("km3", "area_1_km2", "area_10_km2"):
                assert float(r[key]) == pytest.approx(float(r["coarse_" + key]), rel=.01)
            if folder == field.AUDIT:
                sample, meta = study.inputs(r["run"])
                assert meta["input_sha256"] == r["input_sha256"]
                assert len(sample.xy) == int(r["sites"])

    summary = field.read_csv(field.AUDIT / "sensitivity.csv")
    study_rows = field.read_csv(field.AUDIT / "bands.csv")
    contours = field.read_csv(bands.LEVELS)
    assert len(study_rows) == len(contours) + 1
    for row, level in zip(study_rows[:-1], contours, strict=True):
        assert float(row["upper_cm"]) == float(level["thickness_cm"])
        assert float(row["published_area_at_upper_km2"]) == float(level["area_km2"])
    for previous, row in zip(study_rows[:-2], study_rows[1:-1], strict=True):
        assert row["lower_cm"] == previous["upper_cm"]
        width = (float(row["upper_cm"]) - float(row["lower_cm"])) * 1e-5
        lo, hi = (width * float(r["published_area_at_upper_km2"]) for r in (row, previous))
        assert float(row["min_published_km3"]) == pytest.approx(lo)
        assert float(row["max_published_km3"]) == pytest.approx(hi)
        assert row["comparison"] == bands.decision(
            [float(row[k]) for k in ("release_km3", "refined_km3")], lo, hi)
    integral = json.loads((study.PACKET / "earth-integrals.json").read_bytes())["volumes_km3"][1]
    assert float(summary[0]["km3"]) == pytest.approx(integral)
    assert [r["comparison"] for r in study_rows] == ["open", "above", "unresolved"] + ["below"] * 7 + ["open"]
    for resolution in ("coarse_km3", "release_km3", "refined_km3"):
        assert sum(float(r[resolution]) for r in study_rows) == pytest.approx(integral, rel=1e-5)
