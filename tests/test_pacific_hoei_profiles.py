"""Offline replay of the registered 1707 profile and geographic stress controls."""
from collections import defaultdict
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.european_airfall import read_csv
from benchmarks.pacific_hoei_components import TERMS, separate
from benchmarks.pacific_hoei_ground import Surface, ll, pixels, shapes, slope
from benchmarks.pacific_hoei_origin import BACKEND, ENGINE, NEW, OUT, PANELS, layout
from benchmarks.pacific_hoei_profiles import LEVELS, MASKS, changes, grid, query_grid, refinement
from benchmarks.pacific_hoei_review import rows_of
from benchmarks.pacific_hoei_site_controls import (
    CASES, RESULT, benchmarks, group_summary, terrain_compare, trial_sites,
)
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular.field import Coefficients, RegionalField
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation, SHAPES, basis

RECORD = OUT/"results"


def sums(name):
    return read_csv(RECORD/f"{name}.csv")


def test_rule_breaks_spherical_areas_and_axis():
    vent = (138., 35.)
    radius = 2.477
    x, a, r, bands, ids = grid(vent, radius, "coarse")
    np.testing.assert_allclose(EarthDomain.wgs84(35.).rho(x), r)
    assert not np.allclose(np.linalg.norm(x, axis=1), r, rtol=1.e-6)
    assert a[r < radius].sum() == pytest.approx(np.pi*radius**2, abs=1.e-10)
    assert (a > 0.).all() and len(np.unique(ids)) == len(bands)
    assert a.sum() == pytest.approx(16*np.pi, abs=1.e-10)


def test_caps_masks_and_different_refinement_flags():
    depth = np.array([[10., 20., 30.], [10., 100., 200.], [300., 500., 550.]])
    area = np.array([1., 2., 3.])
    inner = np.array([True, True, False])
    masks = {label: np.array([False, True, False]) for label in MASKS}
    whole = depth @ area*1.e-5 + .12
    treated = list(changes(depth, area, inner, masks, whole))
    lookup = {(q["level"], q["treatment"]): q for q in treated}
    assert lookup["median", "drop_inner"]["loss_km3"] == pytest.approx(.0021)
    assert lookup["median", "cap_40cm"]["loss_km3"] == pytest.approx(.0012)
    assert lookup["median", "cap_100cm"]["loss_km3"] == 0.
    assert lookup["median", "craters"]["loss_km3"] == pytest.approx(.002)
    assert lookup["q75", "cap_100cm"]["remaining_km3"] == pytest.approx(.12+.0195)
    for q in treated:
        assert q["loss_km3"]+q["remaining_km3"] == pytest.approx(whole[LEVELS.index(q["level"])])
    trial = dict(changes=treated, cumulative={"inner": [.03]*3, "km3": [.08]*3})
    assert refinement(trial, trial, [.08]*3)["passed"]
    assert not refinement(trial, trial, [.082]*3)["passed"]
    shift = [treated[0] | {"loss_share": .021}, *treated[1:]]
    assert not refinement(trial, dict(trial, changes=shift), [.08]*3)["passed"]


def test_component_mean_not_mixture_quantile():
    """Different intercepts and shape indices distinguish posterior log means from log medians."""
    xy = np.array([[0., 0.], [2., 1.], [3., -4.]])
    design = (3., .5, 1.)
    mode = Continuation("crosswind-polar", 2., (.4,)*16)
    m = basis(xy, 1., *design, "wrapped", mode).shape[1]
    beta = np.zeros((3, m))
    beta[:, 0] = [0., 1., 2.]
    beta[:, 1] = [-1., 1., 0.]
    beta[1, -2] = 3.
    w = np.array([.25, .25, .5])
    codes = np.arange(1, 4)*len(SHAPES)-1
    item = Coefficients(design, np.arange(3), codes, beta, np.eye(m)*.001)
    r = RegionalField(1., w, [item], continuation=mode)
    terms, expected, rows = separate(SimpleNamespace(regional=r, source=None), xy)
    assert len(rows) == 3 and set(x["branch"] for x in rows) == {"base", "finite", "full"}
    assert sum(x["weight"] for x in rows) == pytest.approx(1.)
    assert terms[TERMS.index("intercept"), 0] == pytest.approx(5.)
    assert terms[TERMS.index("dilution"), 0] == 0.
    assert terms[TERMS.index("dilution"), 1] < 0.
    np.testing.assert_allclose(terms.sum(axis=0), expected)
    np.testing.assert_allclose(expected, w @ r.distribution(xy).means)
    # The half-weight plateau needs the signed-tail solver used for these fits.
    # The limiting middle and upper tails balance just below their midpoint.
    with using_numerics(BACKEND):
        median = r.distribution(xy).quantiles((.5,))[0, 0]
    middle = r.distribution(xy).means[1:, 0].mean()
    assert middle-.01 < median < middle
    assert median-expected[0] > .95


def test_shape_validity_terrain_scaling_and_archived_cells():
    vent = layout()[-1]["opening"]
    pair, geo = shapes(vent)
    assert all(p.is_valid for p in pair)
    iii = geo["craters"]["III"]
    assert not iii["raw_valid"] and min(iii["valid_areas_km2"]) == pytest.approx(iii["overlap_previous_km2"])
    assert geo["area_km2"] == pytest.approx(1.80031, abs=1.e-5)
    x, y = pixels(13, np.array([vent[0]]), np.array([vent[1]]))
    u, v = ll(13, x, y)
    x2, y2 = pixels(13, u, v)
    assert (x2 == x).all() and (y2 == y).all()
    # Locally ~15.6 m in one cell. Two cell centres differ by 31.2 m.
    test = slope(13, np.repeat(x, 2), np.repeat(y, 2), np.array([3120., 0.]), np.array([0., 3120.]))
    np.testing.assert_allclose(test, 45., atol=.2)
    terrain = Surface()
    points = [r for r in sums("controls") if r["panel"] == "core"]
    lon = np.array([float(r["lon"]) for r in points])
    lat = np.array([float(r["lat"]) for r in points])
    for z in (13, 14):
        elev, angle = terrain.query(z, lon, lat)
        np.testing.assert_allclose(elev, [float(r[f"elev{z}_m"]) for r in points])
        np.testing.assert_allclose(angle, [float(r[f"slope{z}_deg"]) for r in points])
    with pytest.raises(ValueError, match="coverage"):
        terrain.query(13, lon+1, lat)
    panel = next(r for r in sums("panels") if r["scenario"] == "core")
    xy, area, _, _, ids = grid(vent, float(panel["inner_km"]), "fine")
    elev, angle = query_grid(terrain, vent, xy)
    fine = [r for r in sums("rings") if r["panel"] == "core" and r["final"] == "True" and r["level"] == "median"]
    for i, r in enumerate(fine):
        assert area[(ids == i) & (angle >= 30.)].sum() == pytest.approx(float(r["above_30_deg_km2"]))
        assert elev[ids == i].min() == pytest.approx(float(r["min_elev_m"]))


def test_profiles_reconcile_primary_results_and_signed_direction():
    for folder in (RECORD, RESULT):
        receipt = json.loads((folder/"receipt.json").read_bytes())
        assert receipt["engine_sha256"] == ENGINE
        for name, checksum in receipt["products"].items():
            assert sha256((folder/name).read_bytes()).hexdigest() == checksum
    first = {v["scenario"]:v for v in read_csv(OUT.parent/"opening-study/results/surveys.csv")}
    current = {v["scenario"]:v for v in sums("panels")}
    assert list(current) == list(PANELS) and len(current) == 15
    cumulative = {(r["panel"], r["radius"], r["level"]): float(r["integral_km3"])
                  for r in sums("cumulative") if r["final"] == "True"}
    running = defaultdict(float)
    for ring in sums("rings"):
        if ring["final"] == "True" and float(ring["to_km"]) <= float(current[ring["panel"]]["inner_km"]):
            running[ring["panel"], ring["level"]] += float(ring["integral_km3"])
    for name, panel in current.items():
        assert panel["passed"] == "True"
        for q in LEVELS:
            assert running[name, q] == pytest.approx(cumulative[name, "inner", q])
            if name not in NEW:
                assert panel["input_sha256"] == first[name]["input_sha256"]
                assert panel[q+"_map_km3"] == first[name][q+"_map_km3"]
    for r in sums("changes"):
        total = float(current[r["panel"]][r["level"]+"_map_km3"])
        assert float(r["loss_km3"])+float(r["remaining_km3"]) == pytest.approx(total, abs=1.e-9)
    primary = {r["action"]:r for r in sums("contrasts") if r["comparator"] == "core-original"
               and r["level"] == "median"}
    assert float(primary["drop_inner"]["original_km3"]) < 0
    assert float(primary["drop_inner"]["remaining_difference_km3"]) > 0
    assert all(v["magnitude_decreased"] == "True" for k, v in primary.items() if k.startswith("cap_"))
    assert primary["craters"]["magnitude_decreased"] == "False"
    for row in sums("components"):
        assert sum(float(row[k]) for k in TERMS) == pytest.approx(float(row["expected_log_cm"]), abs=1.e-10)


def test_held_site_stresses_and_preservation_qualifications():
    old = list(terrain_compare())
    assert old[0]["rise_to_lower_saddle_m"] == 10 and old[1]["rise_to_lower_saddle_m"] == 21
    assert old[2]["rise_to_lower_saddle_m"] == ""
    assert 2 < old[1]["area_ratio"] < 2.15
    locations = list(trial_sites())
    chunks = rows_of("predictions.csv.gz", (RESULT/"predictions.csv.gz").read_bytes())
    assert len(chunks) == 4750 and len(locations) == 950
    limits = benchmarks()
    assert not limits["TS55-01"] and not limits["Loc3"]
    assert limits["TS55-03"] == {"acidic":10.}
    for panel in CASES:
        selected = [r for r in chunks if r["panel"] == panel]
        for row, point in zip(selected, locations, strict=True):
            assert (row["site"], row["mode"]) == (point["site"], point["mode"])
            assert float(row["lon"]) == pytest.approx(point["lon"], abs=1.e-8)
            assert float(row["lat"]) == pytest.approx(point["lat"], abs=1.e-8)
            row["in_crater"] = row["in_crater"] == "True"
            for k in LEVELS:
                row[k+"_cm"] = float(row[k+"_cm"])
        check = list(group_summary(selected, limits))
        results = [r for r in read_csv(RESULT/"sensitivity.csv") if r["panel"] == panel]
        assert len(check) == len(results) == 150
        for r, s in zip(check, results, strict=True):
            assert str(r["above"]) == s["above"] and str(r["above_inside"]) == s["above_inside"]
            assert r["min_cm"] == pytest.approx(float(s["min_cm"]))
            if r["site"] == "TS55-03":
                assert r["above"] == r["n"] and not r["inside"]
            if r["site"] == "TS55-02" and panel == "core" and r["level"] == "median" and r["family"] == "ring_250m":
                assert r["above"] == 22


def test_readable_vector_summary():
    from xml.etree import ElementTree
    from benchmarks.pacific_hoei_profile_figure import draw
    source = (OUT/"profiles.svg").read_bytes()
    assert draw() == source
    root = ElementTree.fromstring(source)
    assert root.attrib["role"] == "img" and root.attrib["aria-labelledby"] == "title desc"
    description = " ".join(root.itertext())
    assert all(s in description for s in ("0.244", "0.545", "0.391", "0.339", "First site at 2.42 km"))
