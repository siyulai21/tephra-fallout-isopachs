"""Independent source, sampling and geographic checks for the 2019 survey."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import gzip
from itertools import combinations, product
import math
from statistics import fmean, mean, pvariance

import pytest

from benchmarks import iceland_katla as ka


def audit(name):
    with (ka.OUTPUT / (name+".csv")).open() as f:
        return list(csv.DictReader(f))


def test_retained_data_rebuild_without_network():
    built = ka.build()
    assert len(built) == 9
    for name, data in built.items():
        assert (ka.OUTPUT / name).read_bytes() == data
    sites = audit("sites")
    assert [(r["name"], int(r["sections"]), int(r["recovered_readings"])) for r in sites] == [
        ("Hellnaska", 12, 0), ("Fremri-Tólfahringar", 12, 0), ("Núpsheiði", 12, 0),
        ("Krókur", 12, 0), ("Hnausar", 12, 0), ("Snæbýlisheiði", 21, 210)]
    assert {r["decision"] for r in sites} == {"preservation_only"}
    assert sum(int(r["tephra_n"]) for r in sites) == 810
    assert sites[-1]["reported_difference_mm"] == "-16" and sites[-1]["difference_from_means_mm"] == "-15.1"
    assert sites[-2]["reported_difference_mm"] == "+8" and sites[-2]["difference_from_means_mm"] == "8.8"
    for r in sites:
        assert math.isclose(float(r["modern_to_map_ratio"])*int(r["mapped_reference_mm"]),
                            float(r["modern_tephra_mean_mm"]), abs_tol=2e-8)


def test_one_to_one_data_cells_and_duplicate_position_labels():
    with gzip.open(ka.source.SOURCE / "k1918-mmc2.csv.gz", "rt") as f:
        matrix = list(csv.reader(f))
    data = audit("readings")
    seen = set()
    labels = Counter()
    for row in data:
        group = ord(row["group_column"])-ord("A")
        j = int(row["line"])-1
        assert matrix[j][group] == row["printed_label"]
        assert row["section"] == matrix[1+14*(j//14)][group]
        labels[row["section"], row["printed_label"]] += 1
        for field, offset in (("soil", 1), ("tephra", 2)):
            cell = row[field+"_cell"]
            assert cell not in seen
            seen.add(cell)
            assert cell == chr(ord("A")+group+offset)+str(j+1)
            assert matrix[j][group+offset] == row[field+"_mm"]
    assert len(data) == 210 and len(labels) == 105 and set(labels.values()) == {2}
    assert {r["site_id"] for r in data} == {"K19-06"}
    assert {r["tephra_cell"]: r["tephra_mm"] for r in data if r["section"] in {"A", "U"}}.items() >= {
        "C3": "12", "C8": "14", "C59": "20", "C68": "28"}.items()
    assert len(seen) == 420
    records = audit("sections")
    assert len(records) == 21 and all(r["granulometry_bins"] == "28" for r in records)


def test_variation_scales_recompute_using_exact_cross_products():
    for stats in audit("variation"):
        blocks = defaultdict(list)
        for row in audit("readings"):
            blocks[row["section"]].append(int(row[stats["layer"]+"_mm"]))
        sums = [sum(group) for group in blocks.values()]
        mu = Fraction(sum(sums), 210)
        second = Fraction(sum(v*v for block in blocks.values() for v in block), 210)
        explained = Fraction(sum(v*v for v in sums), 2100)-mu**2
        total = second-mu**2
        assert float(stats["pooled_pop_variance_mm2"]) == pytest.approx(float(total), rel=1e-9)
        assert float(stats["mean_within_pop_variance_mm2"]) == pytest.approx(float(total-explained), rel=1e-9)
        assert float(stats["between_share"]) == pytest.approx(float(explained/total), abs=1e-9)
        published_sd = {"tephra": 5.6, "soil": 12.1}[stats["layer"]]
        observed = fmean(math.sqrt(fmean((x-fmean(group))**2 for x in group)) for group in blocks.values())
        assert round(observed, 1) == published_sd
        assert float(stats["pooled_pop_sd_mm"]) > published_sd*3


def test_two_stage_formula_against_all_finite_draws():
    population = ((3, 5, 6), (7, 7, 8), (12, 15, 21), (22, 20, 21))
    summary = ka.hierarchy(population)
    for s in range(1, 5):
        for k in range(1, 4):
            draws = []
            for subset in combinations(population, s):
                for sample in product(*(combinations(group, k) for group in subset)):
                    draws.append(Fraction(sum(map(sum, sample)), s*k))
            estimated = sum(ka.finite_variance(summary, s, k))
            assert estimated == pytest.approx(float(pvariance(draws)), abs=1e-12)
            assert mean(draws) == Fraction(sum(map(sum, population)), 12)
    with pytest.raises(ValueError):
        ka.hierarchy([[1, 2], [3]])
    with pytest.raises(ValueError):
        ka.finite_variance(summary, 5, 2)
    rows = audit("sampling")
    assert all(float(r["mean_rmse_mm"]) == 0 for r in rows if r["readings"] == "210")
    twenty = {int(r["sections"]): float(r["mean_rmse_mm"]) for r in rows
              if r["layer"] == "tephra" and r["readings"] == "20"}
    assert sorted(twenty) == [2, 4, 5, 10, 20]
    assert twenty[2] == pytest.approx(14.022, abs=.001)
    assert twenty[20] == pytest.approx(1.966, abs=.001)


def test_direct_latitude_order_and_disjoint_place_checks():
    rows = {r["printed_name"]: r for r in audit("markers")}
    table = {r["name"]: r for r in audit("sites")}
    n, h = "Núpsheiði", "Hnausar"
    assert float(table[n]["latitude"]) > float(table[h]["latitude"])
    assert float(rows[n]["native_y"]) > float(rows[h]["native_y"])
    assert all(rows[name]["anchor"] == "False" for name in [n, h])
    assert sum(r["anchor"] == "True" for r in rows.values()) == 4
    places = [r for r in audit("place-names") if r["table_name"] in {n, h}]
    assert len(places) == 2
    for place in places:
        assert place["same_spelling"] == "True"
        assert float(place["table_to_feature_m"]) < 300
        assert float(place["swapped_to_feature_m"]) > 2400
        point = rows[place["table_name"]]
        assert float(point["omit_control_same_name_min_m"]) > 2000
        assert float(point["omit_control_other_max_m"]) < 320
    d = {(r["first"], r["second"]): float(r["geodesic_km"]) for r in audit("distances")}
    assert len(d) == 15 and min(d, key=d.get) == ("K19-04", "K19-05")
    assert d["K19-03", "K19-04"] == pytest.approx(3.7844, abs=1e-4)
    # A separate check on the north-south spacing, insensitive to map registration.
    rough_km = (float(table[n]["latitude"])-float(table[h]["latitude"]))*111.5
    assert d["K19-03", "K19-05"] == pytest.approx(rough_km, abs=.01)
    assert len(rows) == len(table) == 6


def test_mismatched_missing_rows_rejected(monkeypatch):
    sets = {i: ka.supplemental_csv(i) for i in (1, 2)}
    monkeypatch.setattr(ka, "supplemental_csv", sets.__getitem__)
    sets[2][3][1] = "122"
    with pytest.raises(ValueError, match="section mean"):
        ka.sections_and_readings()
    sets[2][3][1] = "121"
    sets[2][3][0] = "1"
    with pytest.raises(ValueError, match="duplicate labels"):
        ka.sections_and_readings()
