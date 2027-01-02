"""Regression checks on synthetic thickness data and Mazama survey editions."""
import csv
import json
from collections import Counter
from decimal import Decimal

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.core.distributions import LogMixture
from src.empirical_isopach.core.likelihood import censored_terms, interval_log_probability, normal_log_event
from src.empirical_isopach.core.observations import read_observations


@pytest.mark.parametrize("lo,hi", [(-52.,-51.), (40.,40.04), (-.7,.8), (7.,7.000000001)])
def test_interval_mass_and_laplace_derivatives(lo, hi):
    # Independent integration, rescaled at the point of highest density.
    mode = np.clip(0., lo, hi)
    width = hi-lo
    integral = quad(lambda t: np.exp(-.5*((lo+t*width)**2-mode**2)), 0., 1.)[0]
    expected = np.log(integral*width)-.5*(mode**2+np.log(2*np.pi))
    assert interval_log_probability(lo,hi) == pytest.approx(expected, abs=1e-10)
    def terms(f):
        return np.ravel(censored_terms(np.array([f]), np.array([lo]), np.ones(1), True, np.array([hi])))
    value, grad, curvature = terms(0.)
    assert value == pytest.approx(-expected, abs=1e-10)
    delta = 1e-4
    minus, plus = terms(-delta), terms(delta)
    assert grad == pytest.approx((plus[0]-minus[0])/(2*delta), rel=2e-7, abs=1e-6)
    assert curvature == pytest.approx((plus[1]-minus[1])/(2*delta), rel=2e-5, abs=2e-6)


def test_interval_score_in_mixture_and_normal_likelihood():
    y = np.array([.1, -.6, .3, -.5])
    upper = np.array([np.nan, np.nan, np.nan, .4])
    cens = np.array([False, True, True, True])
    lower = np.array([False, False, True, True])
    means = np.array([[-1.] * 4, [1.] * 4])
    sd = np.array([[.7] * 4, [.7] * 4])
    weights = np.array([.25, .75])
    mix = LogMixture(weights, means, sd**2)
    expected = ndtr((upper[3] - means[:, 3]) / sd[:, 3]) - ndtr((y[3] - means[:, 3]) / sd[:, 3])
    assert np.exp(mix.log_score(y, cens, lower, upper)[3]) == pytest.approx(weights @ expected)
    np.testing.assert_allclose(
        np.exp(normal_log_event(y, means[0], sd[0], cens, lower, upper)[3]), expected[0]
    )

def _assert_mazama_retained(current, archived):
    """Replay revised lake, Alberta and Camp Creek logs and the Effingham description."""
    from benchmarks.phase_sources import DATA, index, rows

    revised = index([*rows(DATA / "sources/mazama/dismal.csv"),
                     *rows(DATA / "sources/mazama/core-revisions.csv")], "EvidenceID")
    alberta = index(rows(DATA / "sources/mazama/alberta.csv"), "EvidenceID")
    creek = index(rows(DATA / "sources/mazama/camp-creek.csv"), "EvidenceID")
    for row, old in zip(current, archived, strict=True):
        if old["EvidenceID"] == "B2020-177":
            assert (old["Kind"], old["Thickness"]) == ("measurement", "15")
            assert (row["Kind"], row["Limit_cm"]) == ("upper_limit", "20")
            assert row == dict(old, **alberta["B2020-177"])
            continue
        if old["EvidenceID"] in creek:
            log = creek[old["EvidenceID"]]
            assert log["Kind"] == "lower_limit"
            assert old["Reported_lower_limit_cm"] == log["Limit_cm"]
            assert row == dict(log, Kind="measurement", Thickness=log["Limit_cm"],
                               Limit_cm="", Reported_lower_limit_cm=log["Limit_cm"])
            continue
        if old["EvidenceID"] in revised:
            assert row == dict(old, **revised[old["EvidenceID"]])
            continue
        if "hdl:1880/26787" in old["Reference"]:
            assert row == dict(old, Reference="B. D. Beierle (1997), University of Calgary MSc thesis, "
                               "doi:10.11575/PRISM/13885, chapter 5 (individual lake profiles).")
            continue
        if old["EvidenceID"] != "D2008-EFFINGHAM":
            assert row == old
            continue
        assert row.keys() == old.keys()
        assert {k for k in old if row[k] != old[k]} == {"Reference", "Evidence", "Qualification"}
        assert "1646 cm" in row["Reference"] and "X-radiographs" in row["Reference"]
        assert "microprobe" in row["Evidence"]
        assert "whole local coverage" in row["Qualification"]


def test_registered_mazama_is_new_input_and_legacy_rows_stay_available():
    from src.empirical_isopach.core.catalog import data_directory, dataset_record

    path = resolve_dataset("Mazama")
    record = dataset_record(path)
    data, meta = audited_data(path)
    with (data_directory() / record["reported_file"]).open(newline="") as stream:
        reported = Counter(row["Kind"] for row in csv.DictReader(stream))
    audit = json.loads((data_directory() / record["audit"]).read_text(encoding="utf-8"))
    assert dict(reported) == audit["reported_events"]
    assert len(data.xy) == audit["rows_fitted"] == sum(reported.values())
    # The signed survey stores reported minima as points with their original lower limits.
    assert meta["n_measurements"] == reported["measurement"] + reported["lower_limit"]
    assert meta["n_reported_measurements"] == reported["measurement"]
    assert data.reported_minimum.sum() == reported["lower_limit"]
    assert meta["n_lower_limits"] == 0
    assert meta["n_intervals"] == reported["interval"]
    assert meta["n_upper_limits"] == reported["upper_limit"]

    pre_rivers = data_directory() / "replay/mazama-pre-two-rivers-fitting.csv"
    peat, counts = audited_data(pre_rivers)
    assert (len(peat.xy), counts["n_measurements"], counts["n_intervals"],
            counts["n_lower_limits"], counts["n_upper_limits"]) == (378, 184, 31, 0, 163)
    assert counts["n_reported_measurements"] == 53 and peat.reported_minimum.sum() == 131
    pre_paisley, = (item for item in record["previous_inputs"]
                    if item["file"] == "replay/mazama-pre-paisley-fitting.csv")
    with (data_directory() / pre_paisley["file"]).open(newline="") as stream:
        previous = list(csv.DictReader(stream))
    cave, = (row for row in previous if row["EvidenceID"] == "S2023-CONNLEY2")
    assert (cave["Kind"], cave["Lower_cm"], cave["Upper_cm"]) == ("interval", "28", "30")
    pre_rainier, = (item for item in record["previous_inputs"]
                    if item["file"] == "replay/mazama-pre-rainier-fitting.csv")
    with (data_directory() / pre_rainier["file"]).open(newline="") as stream:
        retained = list(csv.DictReader(stream))
    assert retained == [row for row in previous if row != cave]
    pre_bogs, = (item for item in record["previous_inputs"]
                 if item["file"] == "replay/mazama-pre-glacier-bogs-fitting.csv")
    archived = data_directory() / pre_bogs["file"]
    prior_bogs, receipt_bogs = audited_data(archived)
    assert (len(prior_bogs.xy), receipt_bogs["n_measurements"], receipt_bogs["n_intervals"],
            receipt_bogs["n_lower_limits"], receipt_bogs["n_upper_limits"]) == (328, 182, 31, 0, 115)
    assert receipt_bogs["n_reported_measurements"] == 51 and prior_bogs.reported_minimum.sum() == 131
    with archived.open(newline="") as stream:
        rainier = {row["EvidenceID"]: row for row in csv.DictReader(stream)}
    assert rainier.keys() - {r["EvidenceID"] for r in retained} == {
        "M1974-A", "M1974-B", "M1974-C", "NRCS-MOUNTWOW", "NRCS-UNICORNPEAK"}
    assert [r["EvidenceID"] for r in retained if rainier[r["EvidenceID"]] != r] == ["B2020-104"]
    assert rainier["B2020-104"]["Kind"] == "interval"
    with resolve_dataset("Mazama").open(newline="") as stream:
        latest = {row["EvidenceID"]: row for row in csv.DictReader(stream)}
    pre_soils, = (item for item in record["previous_inputs"]
                  if item["file"] == "replay/mazama-pre-oregon-soils-fitting.csv")
    with (data_directory() / pre_soils["file"]).open(newline="") as stream:
        bogs = {row["EvidenceID"]: row for row in csv.DictReader(stream)}
    assert len(bogs) == 339 and sum(r["Kind"] == "upper_limit" for r in bogs.values()) == 124
    _assert_mazama_retained((latest[key] for key in bogs), bogs.values())
    ceilings = {"NRCS-STEIGER": "124.46", "NRCS-SHUKASH": "99.06", "NRCS-DEEPDISH": "259.08",
                "NRCS-FREMKLE": "35.56", "NRCS-WANOGA": "60.96", "NRCS-SISTERS": "58.42",
                "NRCS-BROWLO": "68", "NRCS-DEADWILMA": "62", "NRCS-KAWAK": "41",
                "NRCS-KLAWHOP": "33", "NRCS-PITSUA": "61", "NRCS-TOOTHCOMB": "75",
                "NRCS-KOTZMAN": "17", "NRCS-IPSOOT": "76.2", "NRCS-CROSSWHITE": "38.1"}
    pre_blues, = (item for item in record["previous_inputs"]
                  if item["file"] == "replay/mazama-pre-blues-fitting.csv")
    with (data_directory() / pre_blues["file"]).open(newline="") as stream:
        paulina = {row["EvidenceID"]: row for row in csv.DictReader(stream)}
    assert len(paulina) == 354 and paulina.keys() - bogs.keys() == ceilings.keys()
    _assert_mazama_retained((latest[key] for key in paulina), paulina.values())
    for key, limit in ceilings.items():
        assert (latest[key]["Kind"], latest[key]["Limit_cm"]) == ("upper_limit", limit)
    assert {key: bogs[key] for key in rainier} == rainier
    assert bogs.keys() - rainier.keys() == {
        "C1989-" + code for code in ("BOW", "NUM", "MCG", "EMG", "GR7", "BEN",
                                     "SNY", "MFK", "CBB", "CL1", "CL4")}
    montana, = (item for item in record["previous_inputs"] if item["file"] == "replay/mazama-montana-fitting.csv")
    before, historical = audited_data(data_directory() / montana["file"])
    assert (len(before.xy), historical["n_measurements"], historical["n_intervals"],
            historical["n_lower_limits"], historical["n_upper_limits"]) == (312, 181, 30, 0, 101)
    assert historical["n_reported_measurements"] == 49 and before.reported_minimum.sum() == 132
    source, = (item for item in record["previous_inputs"] if item.get("phase_baseline"))
    prior, receipt = audited_data(data_directory() / source["file"])
    assert (len(prior.xy), receipt["n_measurements"], receipt["n_intervals"],
            receipt["n_lower_limits"], receipt["n_upper_limits"]) == (304, 179, 29, 0, 96)
    assert receipt["n_reported_measurements"] == 47 and prior.reported_minimum.sum() == 132
    edition = next(item for item in record["previous_inputs"] if item["file"] == "eruptions/Mazama_reviewed.csv")
    previous, old = audited_data(data_directory() / edition["file"])
    assert len(previous.xy) == 271 and old["input_sha256"] != meta["input_sha256"]
    assert old["input_sha256"] == "1554141b67af566055595624bb7295c40c6da4500f95bc78c912e9d8b07a1b29"


def test_mazama_blue_mountains_ceilings_preserve_mineral_depths():
    from src.empirical_isopach.core.catalog import data_directory

    root = data_directory()
    with (root / "sources/mazama/blues-soils.csv").open(newline="") as stream:
        soils = list(csv.DictReader(stream))
    with resolve_dataset("Mazama").open(newline="") as stream:
        current = list(csv.DictReader(stream))
    with (root / "replay/mazama-pre-blues-fitting.csv").open(newline="") as stream:
        previous = list(csv.DictReader(stream))
    with (root / "replay/mazama-pre-kweo-fitting.csv").open(newline="") as stream:
        blues = list(csv.DictReader(stream))
    assert blues[:len(previous)] == previous
    assert len(soils) == 20 and len(blues) == 374
    with (root / "replay/mazama-pre-peat-cores-fitting.csv").open(newline="") as stream:
        with_kweo = list(csv.DictReader(stream))
    assert with_kweo[:-1] == blues
    with (root / "replay/mazama-pre-two-rivers-fitting.csv").open(newline="") as stream:
        with_peat = list(csv.DictReader(stream))
    assert with_peat[:len(with_kweo)] == with_kweo
    by_id = {r["EvidenceID"]: r for r in current}
    assert len(by_id) == len(current)
    _assert_mazama_retained((by_id[r["EvidenceID"]] for r in with_peat), with_peat)
    with (root / "sources/mazama/two-rivers.csv").open(newline="") as stream:
        beds = list(csv.DictReader(stream))
    assert [r["EvidenceID"] for r in beds] == ["B2020-089", "B1991-KD"]
    with (root / "replay/mazama-pre-palmer-fitting.csv").open(newline="") as stream:
        with_rivers = list(csv.DictReader(stream))
    _assert_mazama_retained((by_id[r["EvidenceID"]] for r in with_rivers), with_rivers)
    palmer = by_id["S1987-PALMER"]
    buck = by_id["VS2022-BUCK"]
    meadow = by_id["VS2022-MEADOW"]
    ricksecker = by_id["VS2022-RICKSECKER"]
    sycan = {
        "L2009-BE02": ("measurement", "5", "", "", ""),
        "L2009-BE09": ("interval", "", "", "1.5", "5"),
        "L2009-BE12": ("upper_limit", "", "12", "", ""),
        "HB2024-SCL": ("measurement", "2.5", "", "", ""),
    }
    transect = {
        "W2008-BG04A": ("interval", "", "", "5", "6"),
        "HER2014-STAR": ("measurement", "17", "", "", ""),
        "G1994-RGL2": ("upper_limit", "", "29", "", ""),
        "P1994-BEAUVAIS": ("upper_limit", "", "85", "", ""),
        "K2021-SHADOW-WA": ("interval", "", "", "7", "7.5"),
    }
    fields = ("Kind", "Thickness", "Limit_cm", "Lower_cm", "Upper_cm")
    crowsnest = {"D1978-CR77": ("upper_limit", "", "6.5", "", "")}
    for name, expected in (("sycan.csv", sycan), ("lake-transect.csv", transect), ("crowsnest.csv", crowsnest)):
        with (root / "sources/mazama" / name).open(newline="") as stream:
            logs = list(csv.DictReader(stream))
        assert len(logs) == len(expected)
        assert {log["EvidenceID"] for log in logs} == expected.keys()
        for log in logs:
            key = log["EvidenceID"]
            row = by_id[key]
            assert tuple(row[k] for k in fields) == expected[key]
            for column in ("Lon", "Lat", "Site", "Reference", "Evidence", "Qualification",
                           *fields, "ReportedLower_cm", "ReportedUpper_cm"):
                assert row[column] == log[column]
    assert (palmer["EvidenceID"], palmer["Kind"], palmer["Limit_cm"]) == (
        "S1987-PALMER", "upper_limit", "72")
    assert (buck["EvidenceID"], buck["Kind"], buck["Thickness"]) == ("VS2022-BUCK", "measurement", "2")
    assert (meadow["EvidenceID"], meadow["Kind"], meadow["Thickness"]) == ("VS2022-MEADOW", "measurement", "5")
    assert (ricksecker["EvidenceID"], ricksecker["Kind"], ricksecker["Lower_cm"], ricksecker["Upper_cm"]) == (
        "VS2022-RICKSECKER", "interval", "2", "10")
    for bed, row in zip(beds, with_rivers[len(with_peat):], strict=True):
        for key in ("EvidenceID", "Lon", "Lat", "Reference"):
            assert row[key] == bed[key]
        assert bed["Kind"] == "lower_limit" and row["Kind"] == "measurement"
        assert row["Thickness"] == row["Reported_lower_limit_cm"] == bed["Limit_cm"]
    with (root / "sources/mazama/peat-cores.csv").open(newline="") as stream:
        cores = list(csv.DictReader(stream))
    assert len(cores) == 3
    for log, row in zip(cores, with_peat[len(with_kweo):], strict=True):
        assert log["EvidenceID"] == row["EvidenceID"]
        assert log["unit"] == "cm" and row["Kind"] == "upper_limit"
        assert Decimal(log["base"]) - Decimal(log["top"]) == Decimal(row["Limit_cm"])
    with (root / "sources/mazama/kweo-soil.csv").open(newline="") as stream:
        kweo, = csv.DictReader(stream)
    assert kweo["EvidenceID"] == with_kweo[-1]["EvidenceID"] == "NRCS-KWEO"
    assert kweo["unit"] == "in" and with_kweo[-1]["Kind"] == "upper_limit"
    width = (Decimal(kweo["base"]) - Decimal(kweo["top"])) * Decimal("2.54")
    assert width == Decimal(with_kweo[-1]["Limit_cm"]) == Decimal("63.5")
    for log, row in zip(soils, blues[len(previous):], strict=True):
        assert log["EvidenceID"] == row["EvidenceID"]
        assert log["Kind"] == row["Kind"] == "upper_limit"
        scale = {"inches": Decimal("2.54"), "cm": Decimal(1)}[log["unit"]]
        cm = (Decimal(log["base"]) - Decimal(log["top"])) * scale
        assert 0 < cm == Decimal(log["upper_cm"]) == Decimal(row["Limit_cm"])


def test_young_overprinted_sections_keep_their_own_coordinates_and_readings():
    path = resolve_dataset("Mazama")
    with path.open(newline="") as stream:
        rows = {r["EvidenceID"]: r for r in csv.DictReader(stream)}
    for site, thickness, lon, lat in [
        (95, 358, -121.692090, 43.145777), (97, 425, -121.792281, 43.232371),
        (116, 1200, -122.100973, 42.979377), (134, 75, -122.070585, 43.461211),
        (150, 2000, -122.095544, 42.981157),
    ]:
        row = rows[f"Y1990-A{site:03}"]
        assert row["Kind"] == "measurement"
        assert float(row["Thickness"]) == float(row["Reported_lower_limit_cm"]) == thickness
        np.testing.assert_allclose([float(row["Lon"]), float(row["Lat"])], [lon, lat], rtol=0, atol=1e-6)
    assert all(f"Y1990-A{site:03}" not in rows for site in (100, 110, 111, 112, 141, 142, 143, 154))


@pytest.mark.parametrize("kind,point,limit,lo,hi", [
    ("interval","","",2,2), ("interval","","",0,4), ("interval","","",2,""),
    ("interval",3,"",2,4), ("lower_limit","",2,2,4)])
def test_inconsistent_range_schema_is_rejected(tmp_path, kind, point, limit, lo, hi):
    path = tmp_path/"input.csv"
    path.write_text(f"Lon,Lat,Vent Lon,Vent Lat,Kind,Thickness,Limit_cm,Lower_cm,Upper_cm\n1,1,0,0,{kind},{point},{limit},{lo},{hi}\n")
    with pytest.raises(ValueError):
        read_observations(path)
