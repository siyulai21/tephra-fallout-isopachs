"""Rebuild and challenge the compact evidence for Iceland's preservation controls."""
from collections import Counter
import csv
from itertools import combinations
import json
import math
from statistics import fmean

import pytest

from benchmarks import iceland_control_boxes as boxes
from benchmarks import iceland_control_sources as src
from benchmarks import iceland_controls as ctrl
from benchmarks import iceland_slopes as slope


def table(name):
    with (src.OUT / (name+".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_attribution_and_full_offline_rebuild():
    inventory = json.loads((src.SOURCE / "inventory.json").read_bytes())
    assert len(inventory) == 18 and inventory == src.inventory()
    assert Counter(v["doi"] for v in inventory.values()) == {
        "10.7488/ds/3104": 10, "10.7488/ds/3452": 4, "10.1016/j.palaeo.2017.10.002": 4}
    assert src.digest((src.OUT / "DESIGN.md").read_bytes()) == src.DESIGN
    assert src.digest(boxes.FIGURE.read_bytes()) == boxes.JPEG_SHA
    for rebuild, expected in [(ctrl.build, 13), (boxes.build, 4)]:
        files = rebuild()
        assert len(files) == expected
        for name, data in files.items():
            assert (src.OUT / name).read_bytes() == data
    with pytest.raises(ValueError, match="source revision"):
        list(src.xml_rows("GC1", b"changed"))


def test_every_measurement_matches_worksheet_and_secondary_layer_separated():
    raw = src.csv_rows("worksheet-values.csv")
    by_row = {(r["workbook"], r["sheet"], r["row"]): r for r in raw}
    assert len(raw) == len(by_row) == 1134
    ledger = table("control-ledger")
    assert len(ledger) == 1171  # 1128 data rows, 43 of which carry two distinct reported means
    observed = set()
    for r in ledger:
        key = r["book"], r["sheet"], r["row"]
        col = r["column"]
        cell = key+(col,)
        assert cell not in observed
        observed.add(cell)
        assert r["row"] != "1" and by_row[key][col] == r["value"]
        assert (float(r["value"]) == 0) == (r["printed_zero"] == "True")
        if r["sheet"] == "Sheet2":
            assert r["layer"] == "K1918" and not r["unit"] and r["status"] == "unresolved_unit_and_context"
        else:
            assert r["unit"] == "mm" and r["status"] == "preservation_only"
    assert Counter((r["book"], r["sheet"]) for r in ledger if r["printed_zero"] == "True") == {
        ("GC2", "Sheet2"): 10, ("GC2", "Sheet1"): 18, ("HC", "Sheet1"): 2}
    joins = table("quadrat-keys")
    shared = [r for r in joins if r["shared_label"] == "True"]
    assert len(joins) == 200 and len(shared) == 45
    assert {int(r["quadrat"]) for r in shared} == {8, 9, 10, 17, 23, 26, 27, 32, 35}
    assert all(r["joint_site_confirmed"] == "False" for r in joins)
    for r in shared:
        for name, row in (("Sheet1", "g2011_row"), ("Sheet2", "k1918_row")):
            cell = by_row["GC2", name, r[row]]
            assert (r["quadrat"], r["printed_id"]) == (cell["A"], cell["B"])
    summary = table("control-summary")
    assert Counter(r["support"] for r in summary) == {
        "offset": 1, "quadrat": 1, "unresolved": 1, "unordered": 1, "order_unconfirmed": 1, "hummock_means": 2}


def test_unique_duplicate_vector_and_zero_sensitivities():
    trace = table("quadrat-check")
    assert [r["quadrat"] for r in trace if r["all_zero"] == "True"] == ["22", "37", "38"]
    matches = [(r["quadrat"], r["matching_5_numerals_in_sheet2"]) for r in trace if r["matching_5_numerals_in_sheet2"]]
    assert matches == [("17", "17")]
    for sheet in ["Sheet1", "Sheet2"]:
        assert [int(r["value"]) for r in table("control-ledger") if r["book"] == "GC2" and
                r["quadrat"] == "17" and r["sheet"] == sheet] == [9, 0, 11, 7, 8]
    assert {r["quadrat"] for r in table("quadrat-keys") if r["same_numeral"] == "True"} == {"17"}
    cases = {(r["omit_exact_vector"], r["zero_treatment"], r["support"]): r for r in table("quadrat-sensitivity")}
    assert len(cases) == 12
    positive = cases["False", "positive_readings", "reading"]
    assert positive["n"] == "182" and round(float(positive["sample_cv"]), 2) == .37
    assert cases["False", "positive_readings", "quadrat_mean"]["minimum"] == "8.75"
    assert cases["True", "positive_readings", "quadrat_mean"]["minimum"] == "14"
    assert cases["False", "as_printed", "reading"]["n"] == "200"


def test_crest_hollow_pairing_and_rounding():
    pairs = table("hummocks")
    grains = src.csv_rows("GC-grain.csv")
    assert len(pairs) == 43 and len(grains) == 86
    companions = table("grain-rows")
    assert len(companions) == 86 and {r["alternate_decision"] for r in companions} == {"unresolved_quantity"}
    for j, r in enumerate(pairs):
        for index, label in enumerate(("crest", "hollow")):
            item = grains[2*j+index]
            assert item["position "].strip().lower() == label
            companion = companions[2*j+index]
            assert (companion["location"], companion["position"]) == (str(j+1), label[0].upper())
            assert float(companion["grain_median_um"]) == float(item["median_t"])
            assert int(r[f"other_{label}_row"]) == 2*j+index+2
            assert abs(float(item["thickness_t"])-float(r[f"{label}_mean_mm"])) <= .005
    assert sum(float(r["crest_mean_mm"]) < float(r["hollow_mean_mm"]) for r in pairs) == 39
    summary, = table("hummock-summary")
    assert summary["crest_thicker"] == "4" and summary["ties"] == "0"
    assert float(summary["mean_difference_mm"]) == pytest.approx(30.55814, abs=1e-5)
    assert float(summary["median_ratio"]) == pytest.approx(16/9)
    rows, _, _ = ctrl.sheets()
    rows["GC", "Sheet1"][3]["A"] = "0"
    with pytest.raises(ValueError, match="order or value"):
        ctrl.paired_means(rows)


def test_window_formula_against_all_subsets_and_starts():
    values = [0, 4, 5, 5, 8, 16]
    n = len(values)
    for width in range(1, n+1):
        data = ctrl.window_diagnostic(values, width)
        expected = sum(values)/n
        sample = [sum(d)/width for d in combinations(values, width)]
        window = [sum(values[i:i+width])/width for i in range(n-width+1)]
        assert data["window_bias_mm"] == pytest.approx(fmean(window)-expected, abs=1e-12)
        for key, draws in [("srs", sample), ("window", window)]:
            assert data[key+"_rmse_mm"]**2 == pytest.approx(fmean((x-expected)**2 for x in draws), abs=1e-12)
    for bad in (0, -1, 2.5, n+1):
        with pytest.raises(ValueError):
            ctrl.window_diagnostic(values, bad)
    offsets = [float(r["offset_cm"]) for r in table("control-ledger") if r["book"] == "GC1"]
    assert offsets == [2.5+5*i for i in range(400)]
    assert sum(500 <= x <= 1500 for x in offsets) == 200
    windows = table("transect-windows")
    assert Counter(r["book"] for r in windows) == {"GC1": 3, "HC": 3}
    assert all(float(r["srs_rmse_mm"]) < float(r["window_rmse_mm"]) for r in windows)
    assert all(r["order"] == "assumed_row_order_only" for r in windows if r["book"] == "HC")


def test_native_markers_and_archive_scale_are_distinct():
    ticks, axes, marks = boxes.read_marks()
    assert len(ticks) == 27 and max(abs(t["residual_px"]) for t in ticks) < .46
    assert axes["A"].intercept == pytest.approx(493.2, abs=.1)
    assert axes["B"].intercept == pytest.approx(1096.37, abs=.1)
    assert min(t["printed_mm"] for t in ticks if t["panel"] == "B") == 10
    # Independent visual reading of the native JPEG, tolerance one pixel.
    assert marks["HC"] == pytest.approx([494, 399, 358, 330, 262], abs=1)
    assert marks["GC1"] == pytest.approx([1011, 985, 962, 930, 878], abs=1)
    assert marks["GC2"][0] is None and abs(marks["GC2"][2]-984) <= 1 and abs(marks["GC3"][2]-936) <= 1
    scores = {(r["series"], r["subset"]): r for r in table("box-scales")}
    hc = scores["HC", "all"]
    assert hc["archive_median"] == "10" and float(hc["apparent_median_mm"]) == pytest.approx(20.33, abs=.01)
    assert float(hc["scale_ratio"]) == pytest.approx(2.046, abs=.001)
    assert float(scores["GC1", "5_to_15_m"]["common_axis_rmse"]) > 12
    windows = table("gc1-window-check")
    assert len(windows) == 301
    assert [int(w["first_row"]) for w in windows if float(w["common_axis_rmse"]) < 1] == list(range(297, 303))


def test_morison_sites_subsamples_and_grid_spacing():
    samples = table("morison-samples")
    sites = {r["sample_id"]: r for r in samples if r["support"] == "Whole"}
    split = Counter(r["parent_site"] for r in samples if r["support"] != "Whole")
    assert len(samples) == 122 and len(sites) == 86 and Counter(split.values()) == {2: 12, 3: 4}
    assert len(sites)-12+sum(split.values()) == 110  # Ey split halves replace the combined whole
    assert all(bool(r["depth_mm"]) == (r["support"] == "Whole") for r in samples)
    assert Counter(r["layer"] for r in sites.values()) == {"G2011": 50, "Ey2010": 36}
    assert len({(r["longitude"], r["latitude"]) for r in sites.values() if r["latitude"]}) == 16
    assert sum(not r["longitude"] for r in sites.values()) == 70
    lengths = {(r["first"], r["second"]): r for r in table("morison-distances")}
    assert len(lengths) == 16
    for (a, b), row in lengths.items():
        coords = [(float(sites[i]["longitude"]), float(sites[i]["latitude"])) for i in (a, b)]
        d = ctrl.GEOD.inv(*coords[0], *coords[1])[2]
        assert abs(d - float(row["observed_m"])) <= .0005
        assert abs(d - float(row["nominal_m"]) - float(row["minus_nominal_m"])) <= .0005
    assert float(lengths["FDB00", "FDB04"]["observed_m"]) < 3
    far = [r for r in lengths.values() if float(r["observed_m"]) > 50]
    assert len(far) == 3 and all("FDM04" in (r["first"], r["second"]) for r in far)
    assert float(sites["FDM04"]["longitude"]) == -17.48394


def test_publisher_tables_and_duplicate_labels():
    rows = table("dugmore-census")
    by_id = {r["code"]: r for r in rows}
    assert len(rows) == len(by_id) == 101 and sum(int(r["observations"]) for r in rows) == 5919
    for source, expected in [("S1", (2, 664)), ("S2", (12, 903)), ("S3", (54, 2696)), ("S4", (33, 1656))]:
        items = [r for r in rows if r["source"] == source]
        assert (len(items), sum(int(r["observations"]) for r in items)) == expected
        assert all((r["swapped_axes"] == "True") == (source == "S4") for r in items)
    assert [r["code"] for r in rows if r["location"] == "missing"] == ["k1"]
    assert by_id["k21"]["same_printed_geometry"] == "k22"
    assert by_id["k27"]["same_printed_geometry"] == "k41|k42|k43|k44|k45|k46"
    assert by_id["R b"]["same_printed_geometry"] == "R a"
    assert by_id["Fv_13"]["observations"] == "28" and by_id["Fv_18"]["observations"] == "49"
    classes = table("vegetation-groups")
    assert len(classes) == 9 and sum(int(r["plots"]) for r in classes) == 33
    pairs = table("vegetation-neighbours")
    assert len(pairs) == 23 and all(float(r["ratio_to_nearest_moss"]) > 1 for r in pairs)
    tall = [r for r in pairs if r["place"] == "Fossdalur" and r["cover"] == "tall shrubs"]
    assert len(tall) == 7 and len({r["nearest_moss"] for r in tall}) == 1


def test_axis_order_missing_site_and_weighted_slope_on_synthetic_repeats():
    test = slope.parse(4, 8, ["z", "Test", "G2011", " June 2013", "moss heath", "63.5", "-18.2", "20", "30", "3"])
    assert test.coord == (-18.2, 63.5) and test.date == "June 2013"
    locations = [["Not recorded"]*2, ["-18.2", "63.7"], ["-18.2", "63.7"], ["-18.4", "63.7"]]
    plots = [slope.parse(3, 5+i, [f"site-{i}", *xy, str(dip), str(depth), "2", "1", "20"])
             for i, (xy, dip, depth) in enumerate(zip(locations, [5, 0, 0, 60], [2, 2, 6, 10], strict=True))]
    assert not plots[0].located and plots[1].group == plots[2].group
    with pytest.raises(ValueError, match="No coordinates"):
        _ = plots[0].coord
    fit = slope.slope_record(plots, "higher", "normal", "equal_position")
    assert fit["plots"] == 3 and fit["distinct_coordinates"] == 2 and fit["mean_mm"] == 7
    assert fit["slope_mm_per_degree"] == pytest.approx((10-4)/60)
    assert fit["nominal_p_two_sided"] is None and fit["median_pair_slope"] is None
    vertical = slope.slope_record(plots, "higher", "vertical_sensitivity", "equal_position")
    assert vertical["slope_mm_per_degree"] == pytest.approx((20-4)/60)
    normal = slope.slope_record(plots, "higher", "normal", "all_plots")
    assert normal["plots"] == 4 and normal["unlocated"] == 1
    assert math.isfinite(normal["nominal_p_two_sided"])
    with pytest.raises(ValueError):
        slope.parse(3, 5, ["invalid", "-18", "63", "90", "50", "5", "2", "50"])


def test_omission_groups_partition_each_fitted_sample():
    fits, omissions = table("slope-summary"), table("slope-omissions")
    assert len(fits) == 18 and len(omissions) == 170
    for fit in fits:
        if fit["subset"] != "all_plots":
            continue
        rows = [r for r in omissions if (r["cover"], r["response"]) == (fit["cover"], fit["response"])]
        assert len(rows) == int(fit["distinct_coordinates"])+int(fit["unlocated"])
        omitted = [i for r in rows for i in r["omitted_ids"].split("|")]
        assert len(omitted) == len(set(omitted)) == int(fit["plots"])
        for row in rows:
            assert int(row["plots"]) == len(omitted)-len(row["omitted_ids"].split("|"))
            assert float(row["change_slope"]) == pytest.approx(
                float(row["slope_mm_per_degree"])-float(fit["slope_mm_per_degree"]), abs=2e-9)
        if fit["cover"] == "lower" and fit["response"] == "normal":
            assert min(float(r["slope_mm_per_degree"]) for r in rows) > .99
            assert sum(float(r["nominal_p_two_sided"]) > .05 for r in rows) == 7
