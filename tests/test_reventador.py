"""Checks on reported events, the paired estimates and the withheld-station comparison."""
import numpy as np
import pandas as pd
import pytest

from benchmarks import reventador as sites
from benchmarks import reventador_comparison as study
from benchmarks import reventador_sensitivity as runs


def test_survey_and_position_decisions():
    for file, data in sites.build().items():
        assert data == file.read_bytes()
    reported = sites.INPUT.with_name("reventador-2002-survey-reported.csv")
    assert reported.read_bytes() == sites.INPUT.read_bytes()
    ledger = pd.read_csv(sites.LEDGER).set_index("id")
    assert set(ledger[ledger.accepted_id.isna()].index) == {"S4", "S5", "ANT"}
    near = ledger.loc[["S1", "S2", "S3"]]
    assert (near.epsg == 32718).all() and (near.literal_zone_km > 650).all()
    assert set(ledger[ledger.epsg == 32617].index) == {"S4", "S37", "S38"}
    assert set(ledger[ledger.grid_minus_print_km.abs() > .5].index) == {"S5", "S36", "S68"}
    table = pd.read_csv(sites.INPUT).set_index("EvidenceID")
    assert set(table.index) == set(ledger.accepted_id.dropna())
    assert table.at["S2", "Thickness"] == .4
    assert (table.loc[["S14", "S15"], "Limit_cm"] == .05).all()
    assert table.loc["SEQU", ["Lower_cm", "Upper_cm"]].tolist() == [.3, .5]
    assert table.at["SEQU", "Lon"] == pytest.approx(-78-29/60-19/3600)


def test_inputs_and_numerical_convergence():
    fits = pd.read_csv(sites.AUDIT/"sensitivity.csv").set_index("run")
    probes = pd.read_csv(sites.AUDIT/"site-checks.csv")
    assert tuple(fits.index) == runs.CASES
    for name, row in fits.iterrows():
        data, meta = runs.inputs(name)
        assert len(data.xy) == row.sites and meta["input_sha256"] == row.input_sha256
        assert row.regional_pass
        assert row.km3 == pytest.approx(sum(row[f"{k}_km3"] for k in runs.BANDS))
        assert row.coarse_km3 == pytest.approx(row.km3, rel=.00007)
        assert row.coarse_area_1_km2 == pytest.approx(row.area_1_km2, rel=.003)
        check = probes[probes.run == name]
        assert tuple(check.id) == runs.TESTS
        ids = {r["EvidenceID"] for r in runs.readings(name)}
        assert check.included.equals(check.id.isin(ids))
    assert fits.loc["no-S2", "km3"] > 1.75 * fits.loc["principal", "km3"]
    assert fits.loc["rain", "km3"] < fits.loc["raw", "km3"] < fits.loc["loose", "km3"]


def test_compaction_and_four_level_integral():
    tables = study.compare()
    for name, frame in tables.items():
        pd.testing.assert_frame_equal(frame, pd.read_csv(sites.AUDIT/f"{name}.csv"),
                                      check_dtype=False, check_exact=False, rtol=1.e-8, atol=1.e-10)
    wet = tables["compaction"].query("fraction == 1")
    assert len(wet) == 35 and wet.within_loose_rounding.sum() == 2
    assert tables["compaction"].trial_both.sum() == 65
    areas = (np.log(100/np.array([3., 10., 20., 40.]))/.05)**2
    result = study.exponential(areas)
    assert result["whole"] == pytest.approx(80)
    assert result["outside_3mm_area"] == pytest.approx(2.4*(1+np.log(100/3)))
    assert result["anchored_3mm_tail"] == pytest.approx(result["outside_3mm_area"])
    with pytest.raises(ValueError):
        study.exponential(areas[::-1])


def test_outer_predictions_against_withheld_measurements():
    frame = pd.DataFrame(study.forecasts()).merge(pd.read_csv(sites.AUDIT/"outer-sites.csv"),
                                                 on="row_id", validate="one_to_one")
    beds = frame[frame.kind_y == "measured"]
    assert len(frame) == 17 and len(beds) == 14
    assert beds.change.sum() == pytest.approx(61.846441)
    assert (beds.change > 0).all()
    archive = pd.read_csv(study.PACKET/"heldout.csv.gz").query("design == 'distal'").set_index("row_id")
    archive = archive.loc[frame.row_id]
    np.testing.assert_allclose(archive.bed_median_cm, frame.distal_cm, atol=1.e-9)
    np.testing.assert_allclose(np.log(archive.primary_median_cm), frame.native_log_cm, atol=1.e-9)
    raw = pd.read_csv(sites.INPUT).set_index("EvidenceID").loc[beds.id, "Thickness"]
    for method in ("direct", "exponential"):
        errors = beds[f"{method}_log_cm"].to_numpy() - np.log(raw.to_numpy())
        assert (errors > 0).all()
        np.testing.assert_allclose(errors, beds[f"{method}_signed_error"], atol=1.e-10)
        assert (frame.loc[frame.kind_y != "measured", f"{method}_satisfies"] == 0).all()
    assert (beds.delta < 0).sum() == 6 and (beds.delta == 0).sum() == 8
    assert beds.delta.mean() == pytest.approx(-.140600745)
