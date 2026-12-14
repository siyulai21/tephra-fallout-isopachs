"""Direct scoring, support and paired comparisons for the frozen LM masks."""
import json
from math import exp, log, pi

import numpy as np
import pytest
from scipy.special import ndtr, ndtri

from benchmarks import tajogaite_las_manchas as lm
from benchmarks import tajogaite_las_manchas_cluster as design
from benchmarks import tajogaite_las_manchas_cluster_fit as analysis
from src.empirical_isopach.core.distributions import Marginals


def test_independent_normal_target():
    law = Marginals(np.ones(1), np.array([[log(40.)]]), np.array([[.25]]))
    result = analysis.moments(law, log(80.))
    z = log(2.)/.5
    assert result["cdf"] == pytest.approx(ndtr(z))
    assert result["log_density_per_log_cm"] == pytest.approx(-.5*log(2.*pi*.25)-.5*z*z)
    expected = [40.*exp(.5*ndtri(p)) for p in analysis.QUANTILES]
    assert result["quantiles_cm"] == pytest.approx(expected)
    analysis.verify_law(result, 80.)
    with pytest.raises(ValueError, match="conflicts"):
        analysis.verify_law({**result, "cdf": 0.}, 80.)


def test_design_only_scores_holdouts_in_summary():
    rows = {}
    for plan in analysis.PLANS:
        group = plan in design.GROUPED
        predictions = {}
        for site in design.TARGETS:
            role = design.scope(plan, site)
            if role == "unscored":
                continue
            insample = role == "training comparison"
            values = dict(log_observed_over_median=99. if insample else (-1. if group else 2.),
                          cdf=.4 if group else .99, log_density_per_log_cm=1. if group else -2.)
            predictions[site] = dict(scope=role, laws={k: values for k in analysis.DEFINITIONS})
        rows[plan] = dict(predictions=predictions)
    tables = analysis.summaries(rows)
    summary = lm.read_csv_from_bytes(tables[analysis.SUMMARY])
    pairs = lm.read_csv_from_bytes(tables[analysis.PAIRED])
    assert len(summary) == 16 and len(pairs) == 18
    for row in summary:
        control = row["setting"] == "individual"
        assert row["setting"] != "union-500m"
        assert float(row["mean_abs_log_error"]) == (2 if control else 1)
        assert float(row["mean_log_observed_over_median"]) == (2 if control else -1)
        if row["definition"] == "repeat_preserved_bed":
            assert int(row["repeat_inside_50"]) == int(row["repeat_inside_95"]) == (0 if control else 6)
        else:
            assert not row["repeat_inside_95"]
    for row in pairs:
        assert float(row["repeat_delta_log_density"]) == 3.
        assert float(row["primary_delta_abs_log_error"]) == -1.
    rows["one-LM"]["predictions"]["LM"]["scope"] = "training comparison"
    with pytest.raises(ValueError, match="In-sample"):
        analysis.summaries(rows)


def test_frozen_cluster_results_and_training_identities():
    rows = analysis.verify()
    assert list(rows) == [p for p in design.PLANS if p != "union-500m"]
    assert len({r["posterior_sha256"] for r in rows.values()}) == 9
    assert [len(r["predictions"]) for r in rows.values()] == [6, 1, 1, 1, 1, 1, 6, 6, 6]
    for setting in analysis.SETTINGS:
        group = analysis.cohort(rows, setting)
        assert list(group) == list(design.TARGETS)
        for laws in group.values():
            assert laws["primary_plus_local"]["mean_log_cm"] == pytest.approx(
                laws["repeat_preserved_bed"]["mean_log_cm"])
            assert laws["primary_plus_local"]["sd_log_cm"] < laws["repeat_preserved_bed"]["sd_log_cm"]
            assert laws["primary"]["mean_log_cm"] == pytest.approx(
                laws["fresh_independent_residual"]["mean_log_cm"])
            assert laws["primary"]["sd_log_cm"] < laws["fresh_independent_residual"]["sd_log_cm"]
    baseline = rows["one-LM"]["predictions"]["LM"]["laws"]
    assert baseline["primary"]["quantiles_cm"][2] == pytest.approx(21.76409402)
    assert baseline["repeat_preserved_bed"]["quantiles_cm"][2] == pytest.approx(62.33014658)
    assert baseline["repeat_preserved_bed"]["cdf"] == pytest.approx(.7638968468)


def test_independent_summary_from_geographic_ledger():
    """Identify holdouts by membership, then score measurements against physical quantiles."""
    def table(name):
        return lm.read_csv_from_bytes((design.DEST / name).read_bytes())

    fits = json.loads((design.DEST / "predictions.json").read_bytes())["fits"]
    sites = {r["id"]: r for r in table("masks.csv")
             if r["reported_kind"] == "measurement" and float(r["LM_m"]) <= 500}
    assert len(sites) == 6
    scores = {}
    for name, fit in fits.items():
        assert fit["posterior_mass"] == pytest.approx({"length_3km": 1.})
        for site, forecast in fit["predictions"].items():
            row = sites[site]
            assert forecast["observed_cm"] == float(row["value_cm"])
            if row[name] == "train":
                assert name == "one-LM" and site != "LM"
                continue
            if name.startswith("one-"):
                assert name == "one-" + site
            setting = "individual" if name.startswith("one-") else name
            scores.setdefault(setting, {})[site] = forecast["laws"]
    assert set(scores) == {"individual", "lm-500m", "union-1500m", "union-3000m"}
    for row in table("summary.csv"):
        selected = scores[row["setting"]]
        assert set(selected) == set(sites)
        definition = row["definition"]
        observed = np.array([float(s["value_cm"]) for s in sites.values()])
        laws = [selected[s][definition] for s in sites]
        q = np.array([r["quantiles_cm"] for r in laws])
        errors = np.log(observed / q[:, 2])
        expected = [errors.mean(), abs(errors).mean(), np.median(abs(errors))]
        columns = ("mean_log_observed_over_median", "mean_abs_log_error", "median_abs_log_error")
        np.testing.assert_allclose([float(row[k]) for k in columns], expected, atol=5.1e-9, rtol=0)
        if definition == "repeat_preserved_bed":
            assert (errors > 0).all()
            for j, scale in ((0, "95"), (1, "50")):
                covered = (q[:, j] <= observed) & (observed <= q[:, 4-j])
                assert covered.sum() == int(row["repeat_inside_" + scale])
            mean_density = np.mean([r["log_density_per_log_cm"] for r in laws])
            assert abs(float(row["repeat_mean_log_density_per_log_cm"]) - mean_density) < 5.1e-9
    for row in table("paired.csv"):
        site = row["target"]
        grouped = scores[row["setting"]][site]["repeat_preserved_bed"]
        control = scores["individual"][site]["repeat_preserved_bed"]
        change = grouped["log_density_per_log_cm"] - control["log_density_per_log_cm"]
        assert abs(float(row["repeat_delta_log_density"]) - change) < 5.1e-9
