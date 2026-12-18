"""Small analytical and source checks for the retrospective seven-station result."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import log_ndtr, logsumexp, ndtr, owens_t

from benchmarks.wrapped_angular import calbuco_direct as direct
from benchmarks.wrapped_angular import calbuco_screen as screen
from benchmarks.wrapped_angular import calbuco_withheld as study
from src.empirical_isopach.core.observations import Observations


def records():
    return [json.loads((study.FOLDER / name).read_text()) for name in ("ratio.json", "conditional.json")]


def test_named_reports_and_control(calbuco_metadata_engine):
    record, _ = records()
    data, keep, take = study.split()
    training, held = data.subset(keep), data.subset(take)
    assert held.row_ids.tolist() == record["input_rows"] == [9, 18, 19, 20, 28, 43, 48]
    assert training.row_ids[training.censored & ~training.interval].tolist() == [17]
    np.testing.assert_array_equal(held.lower_censored, [True, False, False, True, False, True, True])
    np.testing.assert_allclose(np.exp(held.log_value), [3, .01, .01, 1, .05, 1.5, 1])
    assert record["sites"] == direct.IDS
    for event, (row, name, day, signed) in zip(record["events"], study.TARGETS, strict=True):
        assert event == dict(site=name, s3_row=row, date="2015-" + day, direction=">" if signed > 0 else "<",
                             limit_cm=abs(signed))
    # Independent solution of the two location/scale likelihood score equations.
    control = study.blind(training, held)
    assert control["mean_log_cm"] == pytest.approx(-.23280166, abs=1e-6)
    assert control["sd_log_cm"] == pytest.approx(1.95504106, abs=1e-6)
    assert control["log_joint"] == pytest.approx(-15.24824313, abs=1e-5)
    np.testing.assert_allclose(control["probabilities"], record["location_blind"]["probabilities"], rtol=1e-5)


def test_date_groups_and_literal_reports():
    events = records()[0]["events"]
    dates = ["28 Apr", "30 Apr", "30 Apr", "30 Apr", "2 Jul", "4 Jul", "4 Jul"]
    rows = [dict(row=str(e["s3_row"]), A=e["site"][2:], E=day + " 2015",
                 D=e["direction"] + f'{e["limit_cm"]:g}') for e, day in zip(events, dates, strict=True)]
    rows.append(dict(row="19", A="Cz.17 ", E="29 Apr 2015", D="<1"))
    study.check_dates(rows)
    rows[4]["E"] = "4 Jul 2015"
    with pytest.raises(ValueError, match="S3 date at V-CAL022"):
        study.check_dates(rows)


@pytest.mark.parametrize("rho", [-.4, 0, .4])
def test_joint_ratio_with_opposite_signs(rho):
    # One independent exact observation, then Y1 > 0 and Y2 < 0 in log cm.
    # The point density and nonunit prior cancel, leaving a bivariate orthant.
    data = Observations(np.zeros((3, 2)), np.zeros(3), np.array([0, 1, 1]), np.zeros(3),
                        np.arange(3), lower_censored=np.array([0, 1, 0]))
    gram = np.eye(3) * .64
    gram[1, 2] = gram[2, 1] = rho
    g = SimpleNamespace(mean=np.zeros((1, 3)), gram=gram, independent=.6, prior=.3)
    prior = SimpleNamespace(log_shape_prior=np.log([.2]))
    parts = study.batched.evaluate_selected(data, {0: g}, np.array([0]), (1, 1))
    model = SimpleNamespace(data=data, groups={0: g}, parts=parts)
    numerator = study.evidence(model, prior)
    denominator = np.log(.3 * .2) - .5 * np.log(2 * np.pi * (1 + 1e-9))
    _, _, receipt = study.regional.correction(model, 13, 13579)
    analytic = .25 - np.arcsin(rho) / (2 * np.pi)
    assert np.exp(numerator + receipt["log_evidence_correction"] - denominator) == pytest.approx(
        analytic, abs=2e-4
    )
    cov = np.array([[1, -rho], [-rho, 1]])
    ghk = direct.orthant(np.zeros((1, 2)), cov, np.random.default_rng(1234), 2**17)
    assert np.exp(ghk[0]) == pytest.approx(analytic, abs=.001)


def test_smooth_local_and_independent_variation():
    data = Observations(np.zeros((2, 2)), np.array([1., 1.]), np.array([0, 1]), np.zeros(2), np.arange(2))
    g = SimpleNamespace(basis=np.array([[.5], [.5]]), gram=np.array([[.5, .4], [.4, .5]]),
                        independent=np.sqrt(.5), mean=np.zeros((1, 2)))
    keep, take = np.array([0]), np.array([1])
    updates = {0: study.conditional(g, data, keep, take)}
    probs = study.predict({0: g}, updates, keep, take, data.subset(take), [(0, 0, np.ones(1))], np.ones(1))
    expected = log_ndtr((1 - np.array([.25, .4, .4])) / np.sqrt([.25 - .25**2, .5 - .4**2, 1 - .4**2]))
    np.testing.assert_allclose(np.log(probs[:, 0]), expected, atol=1e-9)


def test_checked_estimates_and_calendars():
    a, b = records()
    for key in ("training_sha256", "held_sha256", "shape_sha256", "sites"):
        assert a[key] == b[key]
    assert len(a["seeds"]) == len(b["seeds"]) == 8 and not set(a["seeds"]).intersection(b["seeds"])
    assert a["seeds"] == list(study.SEEDS)
    for key in ("components", "ordered_ids_sha256"):
        assert a["models"]["train"][key] == a["models"]["matched"][key]
    assert study.flags(a["coarse"], a["fine"]) == a["internal_flags"] == []
    estimates = []
    for level, power in (("coarse", 12), ("fine", 14)):
        ratio, direct_run = a[level], b[str(power)]
        assert ratio["power"] == direct_run["power"] == power and direct_run["checks"]["passed"]
        assert len(ratio["log_joint_by_seed"]) == len(direct_run["log_joint_by_seed"]) == 8
        assert max(direct_run["joint_range"]) < .1
        logs = np.array(direct_run["log_joint_by_seed"])
        np.testing.assert_allclose(logsumexp(logs, axis=0) - np.log(8), direct_run["log_joint"], atol=1e-12)
        np.testing.assert_allclose(direct_run["log_marginal"], np.log(ratio["observed"]), atol=.01)
        for model, value in ratio["log_joint"].items():
            evidence = ratio["log_average_evidence"]
            assert evidence[model] - evidence["train"] == pytest.approx(value, abs=1e-12)
        estimates.extend([*ratio["log_joint"].values(), *direct_run["log_joint"]])
        assert set(direct_run["subsets"]) == set(direct.SUBSETS)
        for key, item in direct_run["subsets"].items():
            assert item["ids"] == [a["sites"][k] for k in direct.SUBSETS[key]]
            assert max(item["log_range"]) < .1
            assert np.ptp([*item["log_joint"], *b["14"]["subsets"][key]["log_joint"]]) < .1
    assert np.ptp(estimates) < .1
    assert min(estimates) > a["location_blind"]["log_joint"] - np.log(6.4e6)
    assert max(estimates) < a["location_blind"]["log_joint"] - np.log(6.1e6)
    fine = a["fine"]
    log_product = sum(np.log(fine["observed"]))
    assert fine["marginal_log_product"] == pytest.approx(log_product)
    assert 33 < np.exp(log_product - fine["log_joint"]["matched"]) < 33.2
    alternate = dict(fine, log_joint_by_seed=[-30.89, -31.11])
    assert "joint scramble range" in study.flags(a["coarse"], alternate)


@pytest.mark.parametrize("rho,slope,lower", [(-.3, 0., -.25), (.6, 0., -.25), (-.3, .9, .45)])
def test_screen_envelope_against_quadrature(rho, slope, lower):
    # X is standard normal. Given X=x, (Y, -Z) has unit conditional variances,
    # correlation rho and both means slope*x. Check Y > 2 and Z < -2.
    cov = np.array([[1., slope, -slope], [slope, 1 + slope**2, -rho - slope**2],
                    [-slope, -rho - slope**2, 1 + slope**2]])
    data = Observations(np.zeros((3, 2)), np.array([lower, 2., -2.]), np.ones(3), np.zeros(3),
                        np.arange(3), lower_censored=np.array([1, 1, 0]),
                        interval_log_upper=np.array([lower + .5, np.nan, np.nan]))
    group = SimpleNamespace(gram=cov - 1.01e-9 * np.eye(3), independent=0., mean=np.zeros((1, 3)), prior=1.)
    logs = screen.bounds(data, group, np.zeros(1), {"one": [1], "both": [1, 2]})

    def integrand(x, both):
        h = 2 - slope * x
        tail = ndtr(-h)
        if both:
            tail -= 2 * owens_t(h, np.sqrt((1 - rho) / (1 + rho)))
        return np.exp(-x**2 / 2) * tail / np.sqrt(2 * np.pi)

    for name in logs:
        truth = quad(integrand, lower, lower + .5, args=(name == "both",))[0]
        assert truth <= np.exp(logs[name][0]) < 3 * truth
    assert screen.log_box_factor(np.array([0., 1e-12, 1e-7, 5000.])).min() == 0


def test_omitted_vs_retained_contributions():
    reference, direct_result = records()
    screen_result = json.loads((study.FOLDER / "screen.json").read_text())
    assert screen_result["omitted"] + screen_result["retained"] == direct_result["details"]["proposed"]
    assert screen_result["retained"] == reference["models"]["train"]["components"]
    retained = reference["fine"]["log_average_evidence"]
    bounds = screen_result["log_upper_mass"]
    margins = [np.logaddexp(0, bounds[k] - retained[k]) for k in ("train", "matched")]
    np.testing.assert_allclose([-margins[0], margins[1]], screen_result["screening_log_shift"])
    assert max(margins) < .00035
    for row in screen_result["witness"]["draws"]:
        excess = row["log_smooth_contribution"] - np.log(reference["fine"]["smooth"])
        assert excess[0] > 9 and excess[1] > 21
        assert max(row["log_observed_contribution"] - np.log(reference["fine"]["observed"])) < -28


def test_figure_reproduces_reported_margins():
    from xml.etree import ElementTree
    from benchmarks.calbuco_withheld_figure import figure

    chart = figure(records()[0])
    assert chart == (study.FOLDER / "probabilities.svg").read_text()
    assert ElementTree.fromstring(chart).tag == "{http://www.w3.org/2000/svg}svg"
