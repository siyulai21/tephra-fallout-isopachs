"""Offline controls for the historical stage. No field, raster or network required."""
from __future__ import annotations

import csv
from io import StringIO
import math

import numpy as np
import pytest

from benchmarks import st_vincent_1902_plate as p


def rows(data, key):
    return list(csv.DictReader(StringIO(data[f"{key}.csv"].decode())))


@pytest.fixture(scope="module")
def run():
    return p.assess()


def test_outputs(run):
    assert len(run) == 14
    for name, data in run.items():
        assert (p.OUT / name).read_bytes() == data, name


def test_inventory():
    source = p.inventory()
    assert source[0]["sha256"] == "9086f0fe88e5b0ebdfa43f7b5c893033312deb5c2ff4d13b901138b367a3c692"
    assert source[1]["sha256"] == "ebf7888d8d1cb7c4fb51505271c143994f273714670291876913e99c79e8e67e"
    assert [r["source"] for r in source[2:]] == ["W"]*4 + ["R"]*3 + ["G"]*3
    assert all("pct:25" in r["url"] for r in source[2:])
    assert sum(int(r["bytes"]) for r in source) < 70_000_000
    assert len(p.read("renderer")) == 4
    assert len(p.read("director")) == 13


def test_line_iterator_is_not_consumed():
    assert p.line(zip([1., 2., 3.], [4., 6., 8.])) == (2., 2.)
    with pytest.raises(ValueError, match="unidentified"):
        p.line([(1., 4.), (1., 5.)])


@pytest.mark.parametrize("version", p.VERSIONS)
def test_projection_inverse_and_orientation(version):
    fits = p.calibrate(version=version)
    for n, frame in fits.items():
        assert frame.ax > 0 and frame.ay < 0
        y = 1244 if n >= 222 else 1842
        assert frame.xy(*frame.ll(1112, y)) == pytest.approx((1112, y), abs=2e-8)
        if n >= 222:
            assert frame.ay == fits[n-2].ay


def test_no_silent_graduation_loss():
    with pytest.raises(ValueError, match="missing"):
        p.calibrate(p.read("ticks")[1:])
    with pytest.raises(ValueError, match="repeated"):
        p.joined(p.read("ticks")[:-1])


def test_overlap(run):
    repeats = [r for r in rows(run, "seams") if r["version"] == "primary"]
    d = [float(r["separation_m"]) for r in repeats]
    assert len(d) == 27 and min(d) == 6.37 and max(d) == 136.14
    joined = p.joined(p.read("ticks"))
    for r in repeats:
        pp, qq = joined[int(r["page"])], joined[int(r["other"])]
        assert pp.ll(*p.pixel(r)) == qq.ll(float(r["other_x_px"]), float(r["other_y_px"]))
    gaps = [r for r in rows(run, "landmarks")
            if r["version"] == "primary" and r["scope"] == "same_pixels"]
    assert [r["id"] for r in gaps] == ["C01", "C02"]
    assert all(62.9 < float(r["from_primary_m"]) < 63.1 for r in gaps)
    assert all(float(r["x_px"]) > 2024 for r in gaps)  # whole-box extrapolation


def test_shoreline_design(run):
    all_sections = p.read("coast")
    assert len(all_sections) == 83
    coast = [r for r in rows(run, "coast") if r["version"] == "primary"]
    primary = [r for r in coast if r["scope"] == "base_page"]
    assert len(primary) == 69
    assert {r["id"] for r in coast if r["scope"] == "same_pixels"} == {
        "W60", "W61", "E60", "E61", "N47", "N48"}
    for r in primary:
        k = int(r["id"][1:])
        if r["id"][0] == "N":
            assert abs(float(r["lon"]) + 61 + k/240) < 5.01e-9
            assert float(r["lat"]) >= 13.35
        else:
            assert abs(float(r["lat"]) - 13 - k/240) < 5.01e-9
    assert sum(r["stroke"] == "absent" for r in all_sections) == 14
    assert len({(r["side"], r["quarter_min"]) for r in all_sections}) == 83


@pytest.mark.parametrize("aligned", [False, True])
def test_admiralty_against_independent_least_squares(aligned):
    # Solve directly with SVD in reordered columns, using log-tan Mercator.
    d = p.read("admiralty_graticule")
    chart = p.Admiralty.fit(d, aligned)
    for axis in ("N", "W"):
        selected = [r for r in d if r["axis"] == axis and r["use"] == "fit"]
        v = np.array([[float(r[k]) for k in ("x_px", "y_px", "minute")] for r in selected])
        x, y, k = v.T
        target = -61 - k/60 if axis == "W" else np.log(np.tan(np.pi/4 + np.deg2rad(13+k/60)/2))
        arr = [np.ones_like(x)]
        if not aligned or axis == "W":
            arr.append(x)
        if not aligned or axis == "N":
            arr.append(y)
        design = np.array(arr).T
        coef = np.linalg.lstsq(design, target, rcond=None)[0]
        pred = np.array([chart.ll(u, w) for u, w in zip(x, y, strict=True)])
        fit = pred[:, 0] if axis == "W" else np.log(np.tan(np.pi/4 + np.deg2rad(pred[:, 1])/2))
        np.testing.assert_allclose(fit, design @ coef, atol=2e-11, rtol=0)
        assert np.ptp(fit) > 0


def test_datum_screen_and_missing_features(run):
    r = rows(run, "chart_screen")
    main = [s for s in r if s["subset"] == "main"]
    assert len(main) == 18 and all(s["meets_screen"] == "True" for s in main)
    assert main[0]["median_distance_m"] == "41.60"
    assert main[0]["median_east_m"] == "-5.33"
    assert main[0]["median_north_m"] == "-21.93"
    assert all(s["spans_both"] == "False" for s in r if s["subset"] in ("no_W", "no_E"))
    assert {r["id"] for r in p.read("admiralty_objects") if r["state"] == "absent"} == {"E18", "E26"}
    comparable = [r for r in rows(run, "chart_comparison")
                  if r["plate"] == "primary" and r["chart"] == "affine"]
    assert len(comparable) == 13
    for v in comparable:
        assert math.hypot(float(v["east_m"]), float(v["north_m"])) == pytest.approx(
            float(v["separation_m"]), abs=0.016)


def test_survey_scope_and_ambiguity(run):
    assert len(p.locations()) == 56
    candidates = {r["reading"]: r for r in p.read("candidates")}
    assert len(candidates) == 15 and candidates["R02"]["state"] == "absent"
    assert candidates["M04"]["comparison"] == candidates["M05"]["comparison"] == "W20 W21"
    assert candidates["M11"]["comparison"] == "E29"
    assert candidates["R09"]["comparison"] == "E07 E08 E09 E10 E11"
    pairs = rows(run, "pairs")
    for a, b, lo, hi in (("E08", "E10", 817, 835), ("E22", "E25", 1038, 1053)):
        d = [float(r["distance_m"]) for r in pairs if (r["first"], r["second"]) == (a, b)]
        assert len(d) == 9 and min(d) > lo and max(d) < hi


def test_independent_scale_and_chimney_comparison(run):
    a, b = rows(run, "waterloo")
    assert a["method"] == "LOC_frame" and b["method"] == "plot_1"
    assert 530 < float(a["centre_m"]) < 535 and abs(float(a["centre_m"])-float(b["centre_m"])) < 1
    assert float(a["closest_boxes_m"]) > 480 and float(b["farthest_boxes_m"]) < 600
    assert all(150 < float(r["distance_m"]) < 155 for r in rows(run, "wallibu"))
    assert float(rows(run, "scale")[4]["metres_per_mile"]) == 1623.97
