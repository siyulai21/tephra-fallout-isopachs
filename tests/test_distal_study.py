"""Checks for the synthetic one-visit design. No released fits are involved."""
from collections import Counter
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from benchmarks.distal_scores import Support, assess_points, brier, point_values
from benchmarks.distal_study import HERE, INDEX, check, choose, contrasts, resolution, summarize
from benchmarks.distal_survey import (CUTS, FOLLOWUP, POLICIES, WORLDS, bins, candidate, channels,
                                      fit, library, survey, target_sites, update)


def test_geometry_and_observation_keys():
    t = WORLDS["turn"]
    counts = Counter()
    for j in range(4):
        reports = survey(t, j, 0)
        r, theta = target_sites(j)
        held = set(theta // 30)
        assert len(reports) == 8 and len(held) == 3 and len(set(zip(r, theta))) == 9
        assert sorted(s.label for s in reports).count("T") == 2
        assert all(s.sector not in held and s.sector*30 != candidate(j)[1] for s in reports)
        counts.update((s.sector, s.radius) for s in reports)
    assert sorted(counts.values()) == [1]*8 + [2]*12
    # A name is not the alternating label of the previous design.
    labels = [s.label for s in survey(t, 0, 0) if s.radius == 7]
    assert labels[-3:] == ["B", "A", "A"]


def test_field_prior_and_analytic_volume():
    old, expanded = library(45), library(45, either=True)
    assert [len(library(k).height) for k in (45, 30, 15)] == [2048, 4608, 18432]
    r, theta = target_sites(2)
    for model in (*FOLLOWUP.values(), expanded):
        d = model.fields(r, theta)
        np.testing.assert_allclose(d["A"] + d["B"], d["T"], rtol=1e-14)
    np.testing.assert_array_equal(np.repeat(old.volume(), 2), expanded.volume())
    np.testing.assert_array_equal(np.repeat(old.fields(r, theta)["T"], 2, axis=0),
                                  expanded.fields(r, theta)["T"])
    t, u = WORLDS["tail"], WORLDS["transfer"]
    np.testing.assert_array_equal(t.fields(r, theta)["T"], u.fields(r, theta)["T"])
    np.testing.assert_array_equal(t.squared_radii(), u.squared_radii())
    assert t.volume() == u.volume() == FOLLOWUP["drift"].volume()
    assert np.all(t.fields(r, theta)["A"] < u.fields(r, theta)["A"])
    assert u.fields(0, 0)["A"][0] / 112 == pytest.approx(.692)
    # Integrate radius analytically, then angle numerically, on a separate formula.
    def angular(degrees):
        return sum(h * (length / (1 - tilt*np.cos(np.radians(degrees-axis))))**2
                   for h, length, axis, tilt in t.terms())
    volume = quad(angular, 0, 360)[0]*np.pi/180*1e-5
    assert t.volume() == pytest.approx(volume, rel=1e-10)
    for i, level in enumerate((1, 10)):
        radii = np.sqrt(t.squared_radii()[0, i])
        crossing = t.fields(radii, np.arange(96)*360/96)["T"]
        np.testing.assert_allclose(crossing, level, rtol=3e-9)


def test_exact_crps_with_ties_truth_outside_and_spatial_indicator():
    x = np.array([5., 1., 1., 3.])
    w = np.array([[.2, .1, .4, .3]])
    risk = (w @ np.abs(x[:, None]-x[None, :]) @ w.T).item()/2
    s = Support.sorted(x)
    for y in (-1, 1, 1.5, 5, 8):
        expected, actual, width, cover, bias = s.score(w, y)
        assert expected[0] == pytest.approx(risk)
        assert actual[0] == pytest.approx((w @ np.abs(x-y)).item() - risk)
        assert width[0] == 4 and cover[0] == (1 <= y <= 5)
        assert bias[0] == pytest.approx((w @ x).item() - y)
    # One deterministic circle against another gives the annulus area.
    forecast = SimpleNamespace(weights=np.ones((1, 1)))
    levels = [[Support.sorted(np.array([9.]))]*4]*2
    out = brier(levels, np.full((2, 4), 4.), forecast, np.ones((1, 1)))
    assert all(v[0] == pytest.approx(5*np.pi) for v in out.values())


def test_two_bit_reversal():
    # Independent source bits, J controls the held contribution and M the measured one.
    for q, r in product((.5, .9), (.5, .9, .95, 1.)):
        risk = 0.
        for observed in (0, 1):
            mass = np.zeros(2)
            for u, v, j, m in product(range(2), repeat=4):
                if (u, v)[m] == observed:
                    mass[(u, v)[j]] += (1-q if j else q) * (1-r if m else r) / 4
            risk += 2 * np.prod(mass) / mass.sum()
        assert risk == pytest.approx((1 - (q*r + (1-q)*(1-r))**2)/2)
        if q == .9:
            assert (risk < .25) == (r > .5)


def test_hidden_identity_and_false_confidence():
    a = bins(np.array([.125, 8.]), CUTS)
    b = a[::-1]
    # Reversing the name preserves total, and makes the half-error channel anonymous.
    likelihoods = {("none", 0): np.ones((2, 1)),
                   ("total", 0): bins(np.full(2, 8.125), CUTS)}
    for p in (0, .2, .5):
        likelihoods["phase", p] = .5 * np.hstack([(1-p)*a+p*b, (1-p)*b+p*a])
    forecasts = update(np.array([.5, .5]), likelihoods)
    actual, _ = forecasts.evaluate({k: v[0] for k, v in likelihoods.items()})
    risk, loss, *_ = assess_points([Support.sorted(np.array([0., 1.]))], [0.], forecasts, actual)
    result = dict(zip(POLICIES, zip(risk, loss)))
    for policy in ("none", "total", "phase50"):
        assert result[policy] == pytest.approx((.25, .25))
    assert result["ignore50"][0] < 2.13e-12
    assert result["ignore50"][1] > .5 - 2.13e-12
    assert bins(.5, CUTS)[0] == .5
    assert bins(1., CUTS)[-1] == pytest.approx(norm.sf(np.log(32)/.3), rel=1e-10, abs=0)
    with pytest.raises(ValueError, match="support"):
        update(np.array([.5, .5]), {("total", 0): np.zeros((2, 1))})


def test_separate_panel_and_held_target_perturbation():
    model, truth = library(45), WORLDS["transfer"]
    reports = survey(truth, 0, 0)
    prior = fit(model, reports)
    site = candidate(0)
    forecasts = update(prior, channels(model, site, CUTS))
    actual, below = forecasts.evaluate(channels(truth, site, CUTS))
    np.testing.assert_allclose(forecasts.predictive @ forecasts.weights,
                               np.broadcast_to(prior, (7, len(prior))), atol=1e-14)
    support = [Support.sorted(x) for x in point_values(model, target_sites(0))["logT"].T]
    y = point_values(truth, target_sites(0))["logT"]
    risk, loss, *_ = assess_points(support, y, forecasts, actual)
    # Separate reader's pairwise distance calculation, before opening our output.
    np.testing.assert_allclose(risk[:6], [.237079677023, .213269637361, .224938887393,
                                         .226658158526, .226678932507, .224938887393], atol=1e-9, rtol=0)
    np.testing.assert_allclose(loss[:6], [.131063485202, .122733557861, .542294850773,
                                         .225664312797, .225333587900, .562797801774], atol=1e-9, rtol=0)
    assert below[2] == pytest.approx(2.6248335814e-7, rel=1e-9)
    y[0] += 50
    altered, changed, *_ = assess_points(support, y, forecasts, actual)
    np.testing.assert_array_equal(altered, risk)
    assert np.all(changed > loss)
    np.testing.assert_array_equal(prior, fit(model, reports))


def test_archive_selection_and_guards():
    data = pd.read_csv(HERE / "trials.csv").set_index(INDEX)
    cross = pd.read_csv(HERE / "crossed.csv").set_index(["training", "candidate", "rotation", "repeat"])
    check(data, cross)
    with pytest.raises(ValueError, match="duplicated"):
        check(data.iloc[:-1], cross)
    computed = pd.DataFrame(summarize(data))
    assert resolution(computed) < .001
    pd.testing.assert_frame_equal(computed, pd.read_csv(HERE / "summary.csv"), atol=1e-7, rtol=1e-8)
    delta = pd.DataFrame(contrasts(data))
    pd.testing.assert_frame_equal(delta, pd.read_csv(HERE / "contrasts.csv"), atol=1e-6, rtol=1e-7)
    group = data.xs(("main", "turn"), level=("design", "world")).copy()
    initial = {k: n for k, _, n in choose(group)}
    group["logT"] = -group.logT * 10
    assert {k: n for k, _, n in choose(group)} == initial
    group["risk"] = .5
    assert all(n == 0 for k, _, n in choose(group) if k.startswith("choose_"))
    cross.iloc[0, 1] += .01
    with pytest.raises(ValueError, match="control"):
        check(data, cross)
