from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json

import pytest

from benchmarks import andes_calbuco as case
from benchmarks.european_airfall import read_csv
from src.empirical_isopach.core.archive import load_inventory
from src.empirical_isopach.core.observations import read_observations


@pytest.fixture(scope="module")
def sites():
    return {r["id"]: r for r in case.localities()}


def test_calbuco_replay_and_likelihood():
    files = case.build()
    for path, content in files.items():
        assert path.read_bytes() == content, path
    data, meta = read_observations(case.INPUT)
    receipt = json.loads(files[case.AUDIT / "provenance.json"])
    assert receipt["rows_reviewed"] == 335
    assert receipt["rows_fitted"] == receipt["distinct_fitted_coordinates"] == len(data.xy) == 205
    assert meta["input_sha256"] == receipt["fitting_sha256"] == sha256(files[case.INPUT]).hexdigest()
    assert meta["vent_lonlat"] == [-72.618, -41.33]
    assert data.interval.sum() == data.censored.sum() == 60
    assert not data.log_sd.any() and not data.reported_minimum.any()
    archive, _ = load_inventory(case.INPUT, case.AUDIT / "archive-sites.json")
    assert len(archive["sites"]) == 30 and not archive["scenarios"]
    assert not {r["id"] for r in archive["sites"]} & {r["EvidenceID"] for r in read_csv(case.INPUT)}


def test_source_column_order_and_recurrence(sites):
    van, reck = case.archived_feeds()
    assert (len(van), len(reck)) == (163, 45)
    assert list(van[0])[-1] == "thickness_max" and list(reck[0])[-1] == "thickness_min"
    assert (sites["V-CAL093"]["value_cm"], sites["V-CAL093"]["upper_cm"]) == ("0.11", "0.12")
    assert sites["R-C4"]["value_cm"] == "58.0"
    assert sites["R-C22"]["accepted_id"] == "R-C11"
    assert sites["V-CAL026"]["accepted_id"] == sites["RT2-c23"]["accepted_id"] == "R-C41"
    assert len(case.CROSSWALK) == 22
    for code, label in case.CROSSWALK.items():
        a, b = sites["RT2-" + code], sites["R-" + label]
        assert a["linked_record"] == b["id"] and not a["kind"]
        assert Decimal(a["source_value_cm"]) == Decimal(b["source_value_cm"])
        assert case.distance(a, b) < 14.2
    assert case.distance(sites["R-T13"], sites["RT2-c2"]) == 0
    assert case.distance(sites["R-T13"], sites["R-C26"]) > 7500
    assert sites["RT2-c1"]["value_cm"] == "0.2"  # model column is 0.30
    assert (sites["RT2-c1"]["longitude"], sites["RT2-c1"]["latitude"]) == ("-71.6401", "-40.7631")
    assert sites["R-C1"]["value_cm"] == "18.0"  # case-sensitive source codes identify different stations


def test_disputed_material_and_zeros(sites):
    for group, n in ((case.TRACE, 9), (case.FLAGGED, 2), (case.ZERO, 5)):
        assert len(group) == n
        assert all(not sites[k]["accepted_id"] and sites[k]["reading"] for k in group)
    assert all(sites[k]["reading"] == "occurrence_only" for k in case.TRACE)
    assert Counter(sites[k]["review_flag"] for k in case.TRACE) == {"trace": 7, "possible-trace": 2}
    assert {r["id"] for r in sites.values() if r["value_cm"] == "0.01"} == {"V-Cz.19", "V-Cz.n.a.1"}
    assert sites["V-Cz.9"]["review_flag"] == "regional-minimum"
    assert sites["H-4"]["kind"] == ""


def test_lakes_ports_and_polar_position(sites):
    # cm from the bed column, not sums of subsample increments
    assert {k: sites[k]["value_cm"] for k in case.LAKE} == {
        "M-LQ02": "13", "M-LQ03": "13", "M-TLS03": "5", "M-LPT06": "7", "M-LPT05": "8", "M-LPT01": "8"
    }
    assert 67 < case.distance(sites["M-LQ02"], sites["M-LQ03"]) < 68
    assert float(sites["M-KAL-49"]["longitude"]) == pytest.approx(-72 - 25.810 / 60, abs=1e-9)
    assert all(sites[k]["reading"] == "unclear_thickness" for k in ("M-LPT07", "M-LPT08"))
    assert not sites["M-EN02"]["longitude"] and sites["M-EN02"]["source_value_cm"] == "13"
    assert not sites["M-KAL-26"]["kind"] and sites["M-KAL-26"]["source_value_cm"] == "30"
    assert float(sites["S-PSM"]["longitude"]) == pytest.approx(-71 - 21/60 - 31/3600, abs=1e-9)
    assert (sites["S-PSM"]["value_cm"], sites["S-PSM"]["upper_cm"]) == ("0.7", "1.2")
    assert (sites["S-PT"]["value_cm"], sites["S-PC"]["value_cm"]) == ("0.5", "0.3")
    assert not any(sites[k]["kind"] for k in ("S-VLA", "S-MLF", "S-PMV"))
    station = sites["RO-DF07"]
    azimuth, _, metres = case.GEOD.inv(-72 - 37/60, -41 - 20/60, float(station["longitude"]), float(station["latitude"]))
    assert azimuth == pytest.approx(62, abs=1e-5)
    assert metres == pytest.approx(13_000, abs=1e-3)
    assert station["value_cm"] == "19"
    assert sum(k.startswith("RO-") for k in sites) == 66  # 65 survey labels plus unresolved KAL22
    with pytest.raises(ValueError):
        case.geographic("71 64 17", "W")


def test_sensitivity_only_adds_the_prespecified_readings(sites, tmp_path):
    from benchmarks.andes_calbuco_sensitivity import tables
    variants = {name: (payload, count) for name, payload, count in tables(sites)}
    assert variants["principal"] == (case.INPUT.read_bytes(), 205)
    assert variants["without-lakes"][1] == 199
    assert variants["include-flagged-ones"][1] == 207
    assert variants["include-cal026"][1] == 206
    for name, added in (("nominal-traces", case.TRACE), ("include-flagged-ones", case.FLAGGED)):
        path = tmp_path / f"{name}.csv"
        path.write_bytes(variants[name][0])
        extra = {r["EvidenceID"] for r in read_csv(path)} - {k for k, r in sites.items() if r["kind"]}
        assert extra == added
    path = tmp_path / "mud.csv"
    path.write_bytes(variants["mud-as-ceiling"][0])
    _, meta = read_observations(path)
    assert meta["n_upper_limits"] == 3 and meta["n_intervals"] == 60


def test_transport_identity_follows_the_training_design(sites, tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from benchmarks.andes_calbuco_sensitivity import effective_mode, tables
    from src.empirical_isopach.models.wrapped_angular.geometry import CROSSWIND_POLAR, LOCAL_DIRECTION
    from src.empirical_isopach.models.wrapped_angular.packet import (
        PROTOCOL_V3, PROTOCOL_V6, effective_mode as packet_mode, protocol,
    )

    # The released selector suppresses the directional slopes for Calbuco's narrow near-vent arc.
    for name, payload, _ in tables(sites):
        path = tmp_path / (name + ".csv")
        path.write_bytes(payload)
        data, _ = read_observations(path)
        mode = effective_mode(data)
        assert mode == packet_mode(data.xy, case.VENT[1]) == CROSSWIND_POLAR, name
        assert protocol(mode) == PROTOCOL_V3
    # The fallback must remain conditional. A well-sampled ring supports both slopes.
    angle = np.arange(32) * np.pi / 16
    ring = SimpleNamespace(xy=3 * np.column_stack((np.cos(angle), np.sin(angle))))
    assert effective_mode(ring) == packet_mode(ring.xy, case.VENT[1]) == LOCAL_DIRECTION
    assert protocol(effective_mode(ring)) == PROTOCOL_V6
