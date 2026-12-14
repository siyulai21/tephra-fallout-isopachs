"""Independent numerical, geospatial and source-object checks for the A16 β appendix."""
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from math import floor
import json
from xml.etree import ElementTree

import numpy as np

from benchmarks import andes_chaiten_loads as audit


def rows(name):
    return audit.read(audit.OUT / (name+".csv"))


def test_figure_objects_and_geometry_links():
    products = audit.run(verify=True)
    for name, data in products.items():
        if name.endswith(".svg"):
            ElementTree.fromstring(data)
    groups = rows("linked")
    assert Counter(r["panel"] for r in groups) == {p: 22 for p in audit.PANELS}
    for key in ("path", "line", "word", "station"):
        assert len({(r["panel"], r[key]) for r in groups}) == 110
    assert all(r["nearest_label"] == "yes" for r in groups)
    assert max(float(r["marker_gap_pt"]) for r in groups) < .90
    assert max(float(r["centre_gap_pt"]) for r in groups) < 8.68
    for station, ids, values in (("F23", [41, 81, 13, 209, 153], ["1.2", "2", "8", "2.2"]),
                                  ("F43", [37, 75, 7, 203, 147], ["-1.5", "146", "66", "0.6"])):
        source = [r for r in groups if r["station"] == station]
        assert [int(r["path"]) for r in source] == ids
        assert [r["printed"] for r in source] == [station, *values]


def test_cumulative_particle_inversion_identifies_workbook_columns():
    checks = rows("column-check")
    grains = rows("grain-check")
    assert len(checks) == 22 and len(grains) == 374
    assert {r["column"] for r in checks} == set("CDEFGHIJKLMNOPQRSTUVWX")
    assert min(float(r["runner_up_max_error_pct_pt"]) for r in checks) > 3.78
    assert all(float(r["recovered_bulk_kg_m3"]) == 1250 for r in checks)
    assert max(float(r["exact_phi_bulk_kg_m3"]) for r in checks) < 1250
    assert sum(abs(float(r["printed_pct"])-float(r["exact_phi_pct"])) > .005 for r in grains) == 131
    for r in grains:
        assert Decimal(r["recovered_pct"]).quantize(Decimal(".01"), rounding=ROUND_HALF_UP) == Decimal(r["printed_pct"])
    for r in checks:
        for key in ("md_phi", "sigma_phi"):
            expected = round(float(r[key]), 1)
            assert expected == float(r["paper_"+key])
            if r["station"] != "F23":
                assert expected == round(float(r["sheet_"+key]), 1)
    v, = [r for r in checks if r["column"] == "V"]
    x, = [r for r in checks if r["column"] == "X"]
    assert (v["station"], x["station"]) == ("F23", "F43")
    for key in ("md_phi", "sigma_phi"):
        assert abs(float(v["sheet_"+key])-float(x[key])) < 1e-11
        assert abs(float(v["sheet_"+key])-float(v[key])) > 1


def test_conditional_thicknesses_with_direct_rounding_and_countermodel():
    observations = rows("inversion")
    bins = rows("grain-check")
    known = [r for r in observations if r["control_beta_cm"]]
    assert len(known) == 20
    assert max(abs(float(r["direct_error_cm"])) for r in known) <= .044
    assert {r["station"] for r in observations if r["sm1a_test_match"] == "no"} == {"F13", "F23", "F43"}
    assert {r["station"]: r["inferred_beta_cm"] for r in observations if not r["control_beta_cm"]} == {
        "F23": "1.0", "F43": "17.0"}
    # Exhaustive check independent of the algebraic interval intersections.
    failures = set()
    for row in observations:
        name = row["station"]
        amounts = [float(b["recovered_pct"]) for b in bins if b["station"] == name]
        assert len(amounts) == 17
        slopes = [sum(amounts[:5])/8, sum(amounts[5:10])/8, sum(amounts[10:])/8]
        target = [float(row[k+"_kg_m2"]) for k in ("lapilli", "coarse", "fine")]
        compatible = []
        for j in range(301):
            q, p, t = (floor(a*j+.5)/10 for a in slopes)
            if [floor(q+.5), floor(p+.5), t] == target:
                compatible.append(j/10)
        value = float(row["inferred_beta_cm"])
        assert compatible == [value]
        assert float(row["conditional_min_cm"]) <= value < float(row["conditional_max_exclusive_cm"])
        if row["control_beta_cm"]:
            assert value == float(row["control_beta_cm"])
        if not row["nearest_tenths_cm"]:
            failures.add(name)
    assert failures == {"F09", "F12", "F13", "F20"}


def test_position_challenges_remain_withheld():
    mapping = {r["station"]: r for r in rows("positions")}
    checks = json.loads((audit.OUT / "registration.json").read_text())
    assert {k for k, r in mapping.items() if r["role"] == "withheld"} == {"F23", "F43", "CH71"}
    assert checks["control_count"] == 19
    assert checks["figures"]["1b"]["leave_one_out_max_m"] < 63
    assert checks["figures"]["6d"]["leave_one_out_max_m"] < 24
    assert max(r["max_residual_pt"] for r in checks["panel_shifts"].values()) < .003
    for figure in ("f1", "f6"):
        assert float(mapping["F43"][figure+"_to_sheet_m"]) > 730
        assert float(mapping["F23"][figure+"_to_sheet_m"]) < 25
        assert float(mapping["F23"][figure+"_to_paper_m"]) > 375
    assert mapping["CH71"]["f6_closest_thesis"] == "D16"
    assert float(mapping["F23"]["sheet_distance_residual_m"]) < -1770
    assert all(abs(float(v["sheet_distance_residual_m"])) < 15 for k, v in mapping.items() if k != "F23")
    controls = {r["station"]: r for r in audit.read(audit.AUDIT / "mass-crosswalk.csv")[:22]}
    assert all(v["sheet_id"] == "AX-"+mapping[k]["column"] for k, v in controls.items())
    for r in mapping.values():
        q = np.array([float(r["sheet_e"]), float(r["sheet_n"])])
        d = np.linalg.norm(q-checks["sheet_distance"]["utm_origin_m"])
        assert abs(d-float(r["origin_to_sheet_utm_m"])) < .02


def test_distal_mass_closure_and_duplicate_accumulation():
    from benchmarks import andes_chaiten_grains as check
    check.run(verify=True)
    sites = check.station_columns()
    assert len(sites) == 42
    bad, = (r for r in sites if r["closure"] == "no")
    assert (bad["station"], bad["column"]) == ("09-14", "AC")
    assert float(bad["recovered_kg_m3"]) > 1142
    assert not bad["derived_md"] and not bad["fine_kg_m2"]
    assert all(abs(float(r["recovered_kg_m3"])-997) < .00004 for r in sites if r is not bad)
    assert all(abs(float(r["derived_md"])-float(r["sm2_md"])) < 1e-5 for r in sites if r is not bad)
    assert all(abs(float(r["derived_sigma"])-float(r["sm2_sigma"])) < 1e-5 for r in sites if r is not bad)
    raw = check.read(check.OUT / "cumulative-anomaly.csv")
    assert raw[1]["AC_formula"] == "AA9+AC8"
    assert all(not r["AC_formula"] for r in raw[2:])
    assert len(raw) == 12
    assert np.array_equal(np.cumsum([float(r["AA"]) for r in raw[1:]]), [float(r["AC"]) for r in raw[1:]])
    assert {r["station"]: r["watt_mm"] for r in sites if r["column"] in ("AA", "AC")} == {
        "09-09": Decimal(".5"), "09-14": Decimal(".5")}


def test_crossplots_expose_different_groups_of_conflicts():
    from benchmarks import andes_chaiten_grains as check
    sites = check.station_columns()
    scatter, _ = check.scatter(sites)
    assert Counter(r["role"] for r in scatter) == {"proximal": 19, "unmatched": 3, "distal": 42}
    assert [r["path"] for r in scatter if not r["comparison"]] == [24, 25, 26]
    assert max(abs(float(r["delta_md_phi"])) for r in scatter if r["comparison"]) < .0016
    assert max(float(r["inferred_md_phi"]) for r in scatter if r["role"] != "distal") < .26
    assert all(abs(float(r["delta_distance_km"])) < .003 for r in scatter if r["role"] == "proximal")
    assert all(abs(float(r["delta_distance_km"])) < .7 for r in scatter if r["role"] == "distal")
    maps, inventory, check_map = check.distal_maps(sites)
    assert check_map["max_withheld_error_pt"] < .217
    assert len(maps) == 42
    assert all(r["7a_text"] == r["paper_md"] for r in maps)
    assert all(sum(bool(r[k+"_text"]) for r in maps) == 41 for k in ("7b", "7c"))
    assert all(r["plotted"] == r["expected_direct"] for r in inventory if r["panel"] == "7b")
    fine = {r["kg_m2"]: r for r in inventory if r["panel"] == "7c"}
    assert fine[Decimal("1.8")]["plotted"] == fine[Decimal("1.3")]["expected_direct"] == 0
    assert fine[Decimal("1.3")]["plotted"] == fine[Decimal("1.8")]["expected_via_0_01"] == 1

def test_unnamed_unit_volume_records_recover_the_effective_sizes():
    from benchmarks.andes_chaiten_closure import infer_diameters
    x = np.asarray([[float(r[f"phi_{i}"]) for i in audit.BINS] for r in rows("particle-increments")])
    result = infer_diameters(x[::-1], 1250, 2140)
    assert result["rank"] == 17 and abs(result["scaled_condition"]-2315.745) < .001
    assert tuple(result["reconstructed_edges_mm"]) == audit.SIEVES
    d = np.array(result["diameter_mm"])
    assert np.allclose(2*d, np.array(audit.SIEVES[1:])+audit.SIEVES[:-1], rtol=1e-10)
    weights = np.pi*2140*(d/1000)**3/6
    assert np.max(abs(x@weights-1250.)) < 1e-9
    assert not np.allclose(audit.SIEVES[10:], audit.EXACT_EDGES[10:])


def test_common_display_convention_does_not_require_a_chosen_density():
    from benchmarks.andes_chaiten_closure import limits

    check = json.loads((audit.OUT / "closure.json").read_text())["display"]
    assert check["controls"] == 20
    assert check["half_even_two_stage_failures"] == ["F12", "F13", "F20"]
    assert check["free_shift_tenths_cm"] == {"F23": ["1"], "F43": ["17"]}
    assert np.allclose(list(map(float, check["shift_endpoints_at_1250"])), [.548007047, .637849970], rtol=1e-8)
    near = list(map(float, check["density_endpoints_shift_0_50"]))
    half = list(map(float, check["density_endpoints_shift_0_55"]))
    unknown = list(map(float, check["density_endpoints_free_shift"]))
    assert np.allclose(near, [1254.754898, 1251.081263], atol=1e-6, rtol=0)
    assert np.allclose(unknown, [1248.932346, 1250.769872], atol=1e-6, rtol=0)
    assert near[0] > near[1] > unknown[1] > half[1] > 1250 > half[0] > unknown[0]
    # A known pair of display inequalities. 3 <= ρ + δ < 4 and 6 <= 2ρ + δ < 7.
    D = Decimal
    assert limits([(D(1), D(3)), (D(2), D(6))], []) == (D("2.5"), D("3.5"))
    assert limits([(D(1), D(3)), (D(2), D(6))], [], D(".5")) == (D("2.75"), D("3.25"))
    lower, upper = limits([(D(1), D(3)), (D(1), D(4))], [])
    assert lower >= upper
