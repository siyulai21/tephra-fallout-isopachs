"""Keep the Hunga crosswalk, geography and conditional experiments synchronized."""
import json

import numpy as np
import pytest

from benchmarks import hunga as field, hunga_geography as geography, hunga_sensitivity as study
from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.visualization.shorelines import local_mask


def test_land_and_core_reconciliation():
    raw = field.read_csv(field.SOURCE)
    for path, contents in field.build(raw).items():
        assert path.read_bytes() == contents
    calibrated = [r for r in raw if r["reflectance"] == "1"]
    assert len(calibrated) == 41
    assert len({(r["latitude"], r["longitude"]) for r in calibrated}) == 38
    ledger = {r["id"]: r for r in field.read_csv(field.AUDIT / "localities.csv")}
    assert ledger["HT13"]["accepted_id"] == "HT15"
    assert ledger["HT15"]["adopted_cm"] == "2.5-2.7"
    assert ledger["HT129"]["accepted_id"] == "HT128"
    assert ledger["HT128"]["adopted_cm"] == "3-4"
    assert ledger["HT117_tot"]["adopted_cm"] == ">4"
    assert ledger["HT76"]["adopted_cm"] == "<1.5"
    (ceiling,) = audited_data(field.FITTING)[1]["interpreted_upper_limits"]
    assert (ceiling["id"], ceiling["row_id"], ceiling["limit_cm"]) == ("HT76", 30, 1.5)
    assert ledger["TM-6"]["adopted_cm"] == "0.5-2"
    archive = json.loads((field.AUDIT / "archive-sites.json").read_bytes())
    omitted = {s["id"] for s in archive["sites"]}
    assert omitted == {"HT1", "HT6", "HT9", "Neiafu"} | {k for k in ledger if k.startswith("TAN-")}
    assert not archive["scenarios"] and len(omitted) == 16
    assert all(not ledger[k]["accepted_id"] for k in omitted)
    raw[8]["latitude"] = "-21.05"
    with pytest.raises(ValueError, match="Repeat coordinates"):
        field.build(raw)


def test_island_mask_without_station_motion():
    rows = field.read_csv(field.REPORTED)
    lon, lat = np.array([[float(r["Lon"]), float(r["Lat"])] for r in rows]).T
    x, y = make_laea_transform(*field.VENT)[0].transform(lon, lat)
    mask = local_mask(x, y, field.VENT, "f").diagonal().copy()
    assert mask.sum() == 45 and mask[-1] == 0
    z = np.zeros_like(lon)
    geography.apply(lon, lat, mask, z)
    assert mask.tolist() == [1]*58 + [0] and rows[-1]["EvidenceID"] == "TM-6"
    assert np.all(z[:-1] > 0) and z[-1] == 0
    # Explicit controls beyond the crop and in the channel between the two Nomuka islands.
    sea = np.array([0, 1], dtype=np.int8)
    geography.apply(np.array([-176.4, -174.80]), np.array([-20.2, -20.272]), sea, np.zeros(2))
    assert sea.tolist() == [0, 0]


def test_stress_cases_preserve_event_types_and_counts():
    assert study.inputs("principal")[1]["input_sha256"] == study.INPUT
    caps = {r["EvidenceID"]: r for r in study.readings("caps")}
    assert len(caps) == 68
    assert (caps["TAN-087-21A"]["Lower_cm"], caps["TAN-087-21A"]["Upper_cm"]) == ("3.1", "5.8")
    assert "TAN-087-21B" not in caps and "TAN-076-18" not in caps
    assert sum(r["Kind"] == "upper_limit" for r in study.readings("ceilings")) == 8
    assert study.readings("trace")[-1]["Thickness"] == "0.01"
    assert study.readings("regional-limit")[-1]["Limit_cm"] == "0.1"
    assert len(study.readings("omit-tongatapu")) == 18
    assert not study.inputs("omit-minima")[0].reported_minimum.any()
    runs = field.read_csv(field.AUDIT / "sensitivity.csv")
    probes = field.read_csv(field.AUDIT / "site-checks.csv")
    assert [r["run"] for r in runs] == list(study.CASES)
    for row in runs:
        name = row["run"]
        data, meta = study.inputs(name)
        assert row["input_sha256"] == meta["input_sha256"]
        assert int(row["sites"]) == len(np.unique(data.xy, axis=0))
        parts = ("inside_50_km3", "band_50_110_km3", "band_110_300_km3", "beyond_300_km3")
        assert sum(float(row[k]) for k in parts) == pytest.approx(float(row["km3"]))
        for key in ("km3", "area_1_km2"):
            assert float(row["coarse_" + key]) == pytest.approx(float(row[key]), rel=.01)
        checks = [p for p in probes if p["run"] == name]
        assert [p["id"] for p in checks] == list(study.TESTS)
        assert [p["median_cm"] for p in checks[:2]] == [row["tm6_cm"], row["neiafu_cm"]]
        included = {r["EvidenceID"] for r in study.readings(name)}
        for p in checks:
            assert (p["included"] == "True") == (p["id"] in included)
