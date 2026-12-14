"""A distinct post-event LP-212 section, retained separately from the published case."""
import json
from math import exp, pi, sqrt

import numpy as np
from scipy.special import ndtr

from benchmarks import tajogaite_las_manchas as lm
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular.conditioning import single_event
from src.empirical_isopach.models.wrapped_angular.fitting import evidence_fingerprint


def test_lm_field_location_and_photographic_scale():
    package = lm.run()
    design = json.loads(package["design.json"])
    assert design["site"] == lm.point()
    assert design["date"] == "2022-01-17"
    assert (design["site"]["Thickness"], design["site"]["Lon"], design["site"]["Lat"]) == (
        "100", "-17.878136", "28.606552")
    assert lm.read_csv_from_bytes(package["section.csv"]) == [design["site"]]
    road = json.loads(package["lp212.json"])
    assert road["item"]["accessInformation"] == "Cabildo Insular de La Palma"
    assert road["editingInfo"]["dataLastEditDate"] == 1600508969366
    assert road["feature"]["attributes"]["NOMENCLATU"] == "LP-212"
    position = design["placement"]
    assert position["epsg"] == 32628 and position["ign_land"]
    assert 1.4 < position["offset_from_road_m"] < 1.7 and 510 < position["road_chainage_m"] < 511
    assert 1474 < position["geodesic_vent_distance_m"] < 1476
    early = position["flows"]["MONIT13"]["along_road_inside_intervals_m"]
    final = position["flows"]["MONIT63"]
    assert 153 < final["nearest_edge_m"] < 155
    assert early[0][0] == final["along_road_inside_intervals_m"][2][0] == 549.62
    assert final["along_road_inside_intervals_m"][0][0] == 274.55
    nearby = lm.read_csv_from_bytes(package["neighbours.csv"])
    assert len(nearby) == 25 and sum(bool(r["accepted_id"]) for r in nearby) == 9
    assert [(r["id"], r["kind"]) for r in nearby if float(r["separation_m"]) <= 100.] == [("R13", "lower_limit")]
    assert 47 < float(nearby[0]["separation_m"]) < 49 and 36 < float(nearby[0]["road_offset_m"]) < 37
    assert [r["id"] for r in nearby if r["kind"] == "measurement"] == ["LP35", "S004", "S415", "LP34", "S268"]
    assert not {r["id"] for r in nearby if r["kind"]} - set(design["probes"])
    tape = design["tape"]
    assert tape["perturbations"] == 256 and tape["deletion_residual_max_px"] < 3.
    assert all(d1 > d2 for d1, d2 in zip(tape["successive_pixel_spacings"], tape["successive_pixel_spacings"][1:]))
    assert 96. < tape["implied_casing_end_reading"] < 100.


def test_lm_changes_only_the_declared_records(tmp_path):
    pairs = lm.scenario_tables()
    assert list(pairs) == ["omit", "section", "bound", "section-omit-R13"]
    assert pairs["omit"] == (lm.REPORTED.read_bytes(), lm.FITTING.read_bytes())
    rows = {k: lm.read_csv_from_bytes(v[1]) for k, v in pairs.items()}
    assert rows["section"][:-1] == rows["omit"] == rows["bound"][:-1]
    assert rows["section-omit-R13"] == [r for r in rows["section"] if r["EvidenceID"] != "R13"]
    assert rows["section"][-1] == {**lm.point(), lm.MARKER: ""}
    assert rows["bound"][-1] == {**lm.point(), "Thickness": "", "Kind": "lower_limit",
                                  "Limit_cm": "100", lm.MARKER: ""}
    standard = {}
    for k, (reported, fitted) in pairs.items():
        path = tmp_path / f"{k}.csv"
        path.write_bytes(reported)
        canonical = fitting_bytes(path)
        if k != "bound":
            assert canonical == fitted
        data, meta, geometry = lm.load_table(fitted)
        standard[k] = evidence_fingerprint(lm.load_table(canonical)[0])
        assert geometry.mode == "local-direction"
        assert data.lower_censored.sum() == int(k == "bound") and not data.interval.any()
        assert meta["n_minima_fitted_as_measurements"] == 20 - int(k == "section-omit-R13")
        if k == "bound":
            assert data.row_ids[data.lower_censored].tolist() == [284]
            assert not np.any(data.censored & data.reported_minimum)
            assert np.isclose(np.exp(data.log_value[data.lower_censored].item()), 100.)
            assert evidence_fingerprint(data) != standard[k]
    assert standard["bound"] == standard["section"]
    assert len(set(standard.values())) == 3


def test_single_lower_event_matches_gaussian_survival_and_conditional_moments():
    # A noncentral limit distinguishes the sign. One latent normal with a
    # scalar loading, plus independent scatter, admits an exact comparison.
    z, a, sigma = 1.15, .9, .41
    sd = np.hypot(a, sigma)
    event = Observations(xy=[[0., 0.]], log_value=[sd*z], censored=[True], log_sd=[0.],
                         row_ids=[2], lower_censored=[True])
    out = single_event(np.array([[a]]), 0., event, sigma)
    survival = ndtr(-z)
    ratio = exp(-z*z/2)/sqrt(2*pi)/survival
    np.testing.assert_allclose(exp(out["logz"]), survival, rtol=1e-12)
    np.testing.assert_allclose(out["mean"].item(), a/sd * ratio, rtol=1e-12)
    np.testing.assert_allclose(out["cov"].item(), 1.-(a/sd)**2 * ratio*(ratio-z), rtol=1e-12)
