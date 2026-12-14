"""Analytic checks for the Las Manchas comparison and later residual diagnostic."""
import json
from math import log

import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks import tajogaite_las_manchas as lm
from benchmarks import tajogaite_las_manchas_fit as study
from benchmarks import tajogaite_las_manchas_residual as review
from src.empirical_isopach.core.distributions import Marginals
from src.empirical_isopach.models.wrapped_angular.geometry import local_kernel


def test_one_probe_gaussian_mixture():
    law = Marginals(np.array([.5, .5]), np.array([[log(10.)], [log(1000.)]]), np.ones((2, 1)))
    stats = review.summarize(law)
    assert stats["prob_ge_100cm"] == pytest.approx(.5, abs=1e-13)
    assert stats["mean_log_cm"] == pytest.approx(log(100.))
    assert stats["quantiles_cm"][2] == pytest.approx(100.)
    shifted = Marginals(np.array([1.]), np.array([[log(100.)-2.]]), np.array([[4.]]))
    stats = review.summarize(shifted)
    assert stats["prob_ge_100cm"] == pytest.approx(ndtr(-1.))
    assert stats["log_density_per_log_cm"] == pytest.approx(-.5*log(8.*np.pi)-.5)


def test_residual_variances_and_independent_spherical_chord():
    # One observation, regional variance 2, local variance 3, nugget 5.
    w, v = review.projection(np.array([[5.]]), np.array([[2., 5.]]), np.array([2., 5.]), np.array([5.]))
    np.testing.assert_allclose(w, [[.2, .5]], atol=1e-14)
    np.testing.assert_allclose(v, [1.6, 2.5], atol=1e-14)
    xy = np.array([[-1., -.6], [0., 0.], [31., .2], [55., 300.]])
    metric = np.array([1./.995, .995])
    for length in (3., 30., 300.):
        direct = review.kernel(xy, xy[:1], .995, length)
        reference = local_kernel(xy*metric, xy[:1]*metric, length)[:, 0]
        np.testing.assert_allclose(direct, reference, atol=1e-13)
        assert direct[0] == 1.


def test_median_ring_boundaries_and_contrast_comparators():
    rule = dict(annulus_quartile_volumes_km3=[[0, i, 2.*i] for i in range(1, 6)], volumes_km3=[0, 15, 30])
    assert study.bands(rule, np.array([0., 3., 19., 30., 300., 12000.])) == [1., 5., 4., 5.]
    assert study.bands(rule, np.array([0., 3., 30., 130., 300., 12000.])) == [1., 2., 7., 5.]
    rule["volumes_km3"][1] += 1
    with pytest.raises(ValueError, match="volume"):
        study.bands(rule, np.array([0., 3., 30., 130., 300., 12000.]))
    rows = {k: dict(median_cm={name: 10. for name in lm.PROBES}, median_rings_km3=[0., 0., 0., v],
                    final_km3=[.5, v, 20.]) for k, v in zip(lm.SCENARIOS, [2., 4., 8., 1.], strict=True)}
    rows["section"]["median_cm"]["R13"] = 8.
    c = study.contrasts(rows)
    assert c["section_vs_omit"]["signed_log_change"] == pytest.approx(log(.8))
    assert c["section_vs_omit"]["largest_abs_log_change_site"] == "R13"
    assert c["bound_vs_section"]["median_map_ratio"] == 2.
    assert c["section-omit-R13_vs_section"]["delta_median_km3"] == -3.


def test_archive_order_checks_and_single_point_differ():
    index, target, difference = review.locate(lm.scenario_tables())
    assert 0 <= index < 282 and target.row_ids.tolist() == [284]
    assert not target.censored.any() and not target.reported_minimum.any()
    assert np.exp(target.log_value[0]) == pytest.approx(100.)
    assert difference < .01
    tables = lm.scenario_tables()
    reported, fitted = tables["section"]
    tables["section"] = (reported, fitted.replace(b"Las Manchas LP-212", b"Las Manchas LP-999"))
    with pytest.raises(ValueError, match="one measured LM row"):
        review.locate(tables)


def test_registered_comparison_and_posthoc_identities(tmp_path):
    comparison = lm.DEST / study.NAME
    rows = study.verify(comparison)
    report = json.loads(comparison.read_bytes())
    assert report["omitted_median_ratio"] == pytest.approx(.2176409402)
    for name, ratio in zip(study.CONTRASTS, [1.0070425, 1.0057682, .99867624], strict=True):
        target, baseline = name
        key = target + "_vs_" + baseline
        item = report["contrasts"][key]
        assert item["lm_ratio"] == pytest.approx(ratio)
        assert item["largest_abs_log_change_site"] == "LP35"
        assert sum(item["delta_rings_km3"]) == pytest.approx(item["delta_median_km3"], abs=1e-14)

    post = json.loads((lm.DEST / "posthoc.json").read_bytes())
    assert post["status"] == "post hoc"
    assert post["comparison_sha256"] == lm.digest(comparison.read_bytes())
    assert post["protocol_sha256"] == study.PROTOCOL and post["engine_sha256"] == study.ENGINE
    index, target, difference = review.locate(lm.scenario_tables())
    assert post["lm_zero_based_sorted_index"] == index and post["lm_csv_line"] == 284
    np.testing.assert_allclose(target.xy[0], post["xy_laea_km"], atol=1e-8)
    assert post["position_roundtrip_m"] < .01 and difference < .01
    assert list(post["scenarios"]) == ["omit", "section"]
    for key, scenario in post["scenarios"].items():
        assert scenario["posterior_sha256"] == rows[key]["posterior_sha256"]
        assert scenario["n"] == rows[key]["input"]["n"] and scenario["lm_in_training"] == (key == "section")
        assert sum(scenario["posterior_mass"].values()) == pytest.approx(1.)
        assert all(max(r.values()) < 1.e-8 for r in scenario["comparison_errors"].values())
        slope = scenario["fixed_component_log_response"]
        if key == "omit":
            assert slope is None
        else:
            assert sum(slope.values()) == pytest.approx(1.)
        laws = scenario["laws"]
        site = laws["primary_plus_local"]
        repeat = laws["repeat_preserved_bed"]
        assert laws["primary"]["quantiles_cm"][1:4] == pytest.approx(rows[key]["lm_quartiles_cm"])
        assert site["mean_log_cm"] == pytest.approx(repeat["mean_log_cm"])
        assert site["sd_log_cm"] < repeat["sd_log_cm"]
        assert scenario["scoring_routine"]["cdf"] == pytest.approx(1.-repeat["prob_ge_100cm"])
        assert scenario["scoring_routine"]["log_score"] == pytest.approx(repeat["log_density_per_log_cm"])
        for law in laws.values():
            quantiles = law["quantiles_cm"]
            assert sorted(quantiles) == quantiles and min(quantiles) > 0.
            assert law["log_observed_over_median"] == pytest.approx(log(100./quantiles[2]))
            assert 0. <= law["prob_ge_100cm"] <= 1.
            assert law["standardized_log_residual"] == pytest.approx(
                (log(100.)-law["mean_log_cm"])/law["sd_log_cm"])
    report["scenarios"]["section"]["numerics"]["passed"] = False
    target_file = tmp_path / study.NAME
    study.put(target_file, report)
    with pytest.raises(ValueError, match="Numerical criteria failed"):
        study.verify(target_file)
