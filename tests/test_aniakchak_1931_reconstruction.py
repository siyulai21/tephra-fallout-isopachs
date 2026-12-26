"""Small independent checks on the T1 release and the two follow-up diagnostics."""

from collections import Counter
from hashlib import sha256
import json

import numpy as np
import pytest

from benchmarks.aniakchak_1931 import AUDIT, FITTING, REPORTED, SOURCE, read_csv
from benchmarks.aniakchak_1931_distance import (
    BANDS, CASES, DEST, PACKET, RULES, band_integrals, contrasts, groups,
)
from benchmarks.aniakchak_1931_draws import shares
from benchmarks.aniakchak_1931_geodesy import table
from benchmarks.aniakchak_1931_holdouts import paired_rows, verify_masks
from benchmarks.aniakchak_1931_study import contrast, digest, verify_prefit
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain


def test_registered_runs_and_probes():
    plan = read_csv(AUDIT / "plan.csv")
    probes = {r["id"] for r in read_csv(AUDIT / "localities.csv") if r["latitude"]}
    assert len(probes) == 102
    engine = json.loads((PACKET / "report.json").read_bytes())["engine_sha256"]
    engines = {"reference": "e2399f0abcd2bcd45245d4300982388064181bbe76b684daf71116da03cc3916",
               "accelerated": engine}
    # Check both editions. The relocated CSVs still have the original hashes.
    assert verify_prefit() == "f23e466339a5e1bda1bc8ee58cb2fa39ee093bdbe12def20872dcfd0c6a96d0c"
    prefit = "f64b180d5b3497cf43a125ca6a4f218b6e1fb31db1b6cb538d3c266927fb3aca"
    historical = (AUDIT / "prefit.sha256").read_bytes().replace(
        b"data/replay/", b"data/inputs/"
    ).replace(b"c4dded5475c2c854ddbd27ee44145527f41b993a7c29ff7bcbd58f53b42b5a1d",
              b"97ba7c2270d598a200268b9b763777c7536805b57eed6dbdd63ddb323daa2455")
    assert sha256(historical).hexdigest() == prefit
    reference = {}
    for backend, expected in engines.items():
        rows = read_csv(DEST / f"{backend}-volumes.csv")
        summaries = {}
        for p, r in zip(plan, rows, strict=True):
            name = r["run"]
            assert (name, r["input_sha256"], r["mode"]) == (p["run"], p["fitting_sha256"], p["mode"])
            assert (r["engine_sha256"], r["numerical_backend"], r["prefit_sha256"]) == (expected, backend, prefit)
            assert r["principal_report_sha256"] == (
                digest(PACKET / "report.json") if name == "principal" and backend == "accelerated" else "")
            result = {}
            for key, value in r.items():
                if key.endswith("_passed"):
                    assert value == "True"
                    result[key] = True
                elif key.endswith(("_km3", "_deg", "_first", "_second")):
                    result[key] = float(value) if value else None
            summaries[name] = result
            if backend == "reference":
                reference[name] = result
            else:
                assert result == pytest.approx(reference[name], rel=1e-6, abs=1e-10)
        changes = list(contrast(summaries))
        assert table(changes) == (DEST / f"{backend}-changes.csv").read_bytes()
        assert {(c["run"], c["reference"]) for c in changes if not .8 <= c["ratio"] <= 1.25} == {
            ("gvp", "principal"), ("gvp", "principal-polar"), ("complete", "principal"),
            ("omit-ash", "principal"), ("omit-repairs", "principal")}
        assert [c["run"] for c in changes if abs(c["fixed_middle_shift_deg"]) >= 15] == ["omit-ash"]
        positions = read_csv(DEST / f"{backend}-positions.csv")
        assert len(positions) == len(probes) * len(plan)
        assert {(r["run"], r["id"]) for r in positions} == {(k, i) for k in summaries for i in probes}
        assert all(0 < float(r["q25_cm"]) <= float(r["median_cm"]) <= float(r["q75_cm"]) for r in positions)
        wall = [float(r["median_cm"]) for r in positions if r["id"] == "N03-38"]
        assert (min(wall), max(wall)) == pytest.approx((14.03, 34.31), abs=.005)
        cm = [[float(r[k]) for k in ("q25_cm", "median_cm", "q75_cm")] for r in positions]
        if backend == "reference":
            original_probes = positions
            original_cm = cm
        else:
            for a, b in zip(original_probes, positions, strict=True):
                for key in ("run", "id", "primary_target"):
                    assert a[key] == b[key]
            np.testing.assert_allclose(original_cm, cm, rtol=1e-6, atol=0)
        for r in read_csv(DEST / "bands.csv"):
            if r["run"] in {"principal", "complete"}:
                assert float(r["total_km3"]) == pytest.approx(summaries[r["run"]]["median_map_km3"], rel=.001)


def test_basal_sample_crosswalk_stays_out_of_likelihood():
    archive = {s["id"]: s for s in read_csv(AUDIT / "localities.csv")}
    samples = {s["worksheet_row"]: s for s in read_csv(SOURCE / "checks/pp1810-b1.csv")}
    rows = read_csv(DEST / "basal.csv")
    assert len(rows) == len({r["b1_row"] for r in rows}) == 11
    for row in rows:
        entry = samples[row["b1_row"]]
        assert (entry["sampleid"], entry["unit"]) == (row["sample"], row["unit"])
        assert 65 <= float(row["SiO2_wt_pct"]) <= 69
        key = row["likely_T1_archive_id"]
        if row["b1_row"] in {"18", "28", "246", "269"}:
            assert row["basal_in_B1"] == "yes" and key == f"PP1810B-{row['b1_row']}"
            assert archive[key]["site"] == row["sample"] and not archive[key]["accepted_id"]
        else:
            assert row["basal_in_B1"] == "no" and not key
    for field in ("K2O_wt_pct", "Zr_ppm", "Y_ppm"):
        assert max(float(r[field]) for r in rows if r["likely_T1_archive_id"]) < min(
            float(r[field]) for r in rows if not r["likely_T1_archive_id"])


def test_verify_even_excluded_rows_and_compare_compatible_beds():
    rows = list(paired_rows())
    assert Counter(r["kind"] for r in rows) == {"point": 4, "interval": 1, "minimum": 5}
    saved = read_csv(DEST / "holdouts.csv")
    for actual, expected in zip(rows, saved, strict=True):
        for key, value in actual.items():
            if isinstance(value, float):
                assert value == pytest.approx(float(expected[key]), abs=1e-12)
            else:
                assert str(value) == expected[key]
        if actual["site"] in {"N03-52", "N03-53"}:
            d, q = map(float, (actual["distal_median_cm"], actual["quadrants_median_cm"]))
            assert 0 < d < q < float(actual["lower_cm"]) == 1
            assert actual["distal_p_reach_min"] < .004
            assert actual["vs_quadrants_lo"] == actual["vs_quadrants_hi"] == pytest.approx(np.log(q/d))
    assert np.mean([r["vs_quadrants_lo"] for r in rows]) > 1
    assert np.mean([r["vs_quadrants_lo"] for r in rows if r["site"] not in {"N03-52", "N03-53"}]) < 0
    sites = dict(enumerate(read_csv(REPORTED), 2))
    partitions = json.loads((PACKET / "partitions.json").read_bytes())
    # Change training only. The test data are intact.
    partitions["geographic-1"]["train"].pop()
    with pytest.raises(ValueError, match="geographic-1 train"):
        verify_masks(sites, partitions)


def test_band_areas_and_order_averages():
    class UnitThickness:
        def quantiles(self, xy, *_args, **_kwargs):
            return np.zeros((1, len(xy)))  # log of one centimetre

    data, meta = audited_data(FITTING)
    domain = EarthDomain.wgs84(meta["vent_lonlat"][1])
    masks, edge, limit = groups(data, domain)
    assert [int(m.sum()) for m in masks.values()] == [37, 34, 34, 31]
    np.testing.assert_array_equal(masks["omit-inner"] & masks["omit-outer"], ~data.reported_minimum)
    with pytest.raises(ValueError, match="incomplete sections"):
        groups(data.subset(np.flatnonzero(~data.reported_minimum)), domain)
    areas = np.pi * np.diff(np.square([0., edge, limit, domain.rho_max]))
    for rule in RULES:
        actual = band_integrals(UnitThickness(), domain, edge, limit, rule, 0)
        np.testing.assert_allclose(actual, areas * 1e-5, rtol=1e-9, atol=0)
    assert contrasts(dict(zip(CASES, [5, 8, 6, 13], strict=True))) == {
        "inner": (3, 7), "outer": (1, 5)}


def test_both_grids_locate_the_effect_beyond_the_sites():
    rows = read_csv(DEST / "bands.csv")
    assert len(rows) == len(RULES) * len(CASES)
    for name in CASES:
        pair = [r for r in rows if r["run"] == name]
        assert [(int(r["order"]), int(r["bearings"])) for r in pair] == [r[:2] for r in RULES]
        coarse, fine = [np.array([float(r[k]) for k in BANDS]) for r in pair]
        np.testing.assert_allclose(coarse, fine, rtol=.01, atol=0)
        for r in pair:
            assert r["regional_passed"] == "True"
            assert sum(float(r[k]) for k in BANDS) == pytest.approx(float(r["total_km3"]), rel=1e-12)
    for order, _, _ in RULES:
        group = {r["run"]: r for r in rows if int(r["order"]) == order}
        total = {k: float(r["total_km3"]) for k, r in group.items()}
        delta = total["complete"] - total["principal"]
        effect = contrasts(total)
        assert min(effect["inner"]) > 0 and np.mean(effect["inner"]) / delta == pytest.approx(.737, abs=.001)
        assert sum(map(np.mean, effect.values())) == pytest.approx(delta)
        outside = float(group["complete"]["beyond_principal"]) - float(group["principal"]["beyond_principal"])
        assert outside / delta == pytest.approx(.701, abs=.001)


def test_draw_annuli_respect_original_indices_and_cutoffs():
    totals = np.arange(1., 201.).reshape(2, 100)
    pieces = np.zeros((5, *totals.shape))
    pieces[3] = totals
    pieces[4, 1, -5:] = totals[1, -5:]
    pieces[3, 1, -5:] = 0
    assert [r["majority"] for r in shares(pieces, totals)] == [20, 20, 0, 5, 5, 5]
    with pytest.raises(ValueError, match="volume draw"):
        list(shares(pieces, totals[::-1]))
    assert [(int(r["count"]), int(r["majority"])) for r in read_csv(DEST / "draws.csv")] == [
        (3276, 1243), (3276, 230), (3276, 0), (820, 820), (820, 820), (820, 470)]
