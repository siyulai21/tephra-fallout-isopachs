"""Independent numerical checks for the frozen Enco tail investigation."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from benchmarks.wrapped_angular.enco_draws import (
    combined, legacy, quadrature, quantile, stratified,
)
from benchmarks.wrapped_angular.enco_screen import condition_all, retained
from benchmarks.wrapped_angular.enco_tail import (
    exceedance_bounds, linearized_volume, shape_parameters, summarize, tangent,
)
from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular import regional
from src.empirical_isopach.models.wrapped_angular.field import Coefficients
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, LOCAL_DIRECTION, NORMALIZED_TRANSPORT, SHAPES, TAPERED_ADVECTION,
)


def toy_data():
    return Observations(
        xy=[[1.6, .2], [.6, 2.2], [-3.4, 1.2], [8.4, 0.]],
        log_value=np.log([55., 15., 8., 3.]), censored=[False]*4,
        log_sd=[.02, .1, 0., .5], row_ids=[3, 7, 9, 13],
    )


def model():
    domain = EarthDomain.wgs84(-32.)
    reg, _ = condition_all(toy_data(), domain, CROSSWIND_POLAR, scales=(3., 48.),
                           noises=(.55,), geometries=((1., 2.),), archives=((0., 1., 1.),))
    return reg, domain


@pytest.mark.parametrize("mode", [CROSSWIND_POLAR, TAPERED_ADVECTION])
def test_direct_point_conditioning_matches_screened_weights_and_marginals(monkeypatch, mode):
    domain = EarthDomain.wgs84(-32.)
    data = toy_data()
    settings = dict(scales=(3., 12.), noises=(.55,), geometries=((1., 2.),),
                    archives=((0., 1., .75), (.5, 3., .25)))
    for key, value in settings.items():
        monkeypatch.setattr(regional, key.upper(), value)
    full, _ = condition_all(data, domain, mode, **settings)
    selected, *_ = fit(data, domain.vent_latitude, continuation=mode)
    keep = retained(full.weights)
    keep_mass = full.weights[keep].sum()
    assert .999 < keep_mass < 1.
    np.testing.assert_allclose(np.sort(full.weights[keep]/keep_mass),
                               np.sort(selected.regional.weights), rtol=1.e-9)
    query = np.array([[0., 0.], [10., 3.], [80., 0.], [500., 0.]])
    distribution = full.distribution(query)
    released = selected.regional.distribution(query)
    for thickness in (-4., 0., 4.):
        # CDF differences after renormalizing a subset cannot exceed its discarded mass.
        value = np.full(len(query), thickness)
        delta = np.abs(distribution.cdf(value) - released.cdf(value))
        assert np.max(delta) <= 1.-keep_mass+1.e-12
    with pytest.raises(ValueError, match="point likelihoods"):
        condition_all(replace(data, censored=[True, False, False, False]), domain, mode, **settings)


def test_jensen_and_markov_bracket_known_lognormal_sum():
    # V = (exp(X) + exp(2X))/2, X ~ N(0,1). The survival function is elementary.
    g = Coefficients((3., 1., 1.), np.array([0]), np.array([0]), np.array([[0.]]), np.eye(1))
    v, gradient, moment = linearized_volume(g, np.zeros((1, 2)), np.array([[1.], [2.]]),
                                           np.array([50_000., 50_000.]))
    np.testing.assert_allclose(v, 1.)
    np.testing.assert_allclose(gradient, 1.5)
    np.testing.assert_allclose(moment, .5 * (np.exp(.5) + np.exp(2.)))
    table = pd.DataFrame({"weight": [1.], "at_mean_km3": v, "log_tangent_sd": gradient[:, 0]/v,
                          "expected_km3": moment})
    for threshold in (.1, 1., 2., 10., 1.e4):
        true = ndtr(-np.log((np.sqrt(1+8*threshold)-1)/2))
        result = summarize(table, {"test": threshold})
        assert 0. <= result["lower_test"] <= true + 1.e-14
        assert true <= result["upper_test"] <= 1.
        if threshold == 1.:
            assert result["lower_test"] == pytest.approx(.5)
    with pytest.raises(ValueError):
        exceedance_bounds(table, 0.)


def test_shape_aliases_share_gain():
    i = SHAPES.index((300., .98, 0.))
    reach, e, bearing, gain = shape_parameters(i + np.arange(3) * len(SHAPES), 192.)
    np.testing.assert_allclose(reach, 300.)
    np.testing.assert_allclose(e, .98)
    np.testing.assert_allclose(bearing, 0.)
    np.testing.assert_allclose(gain, 25.6320804, rtol=1.e-7)


def test_annular_integrals_match_marginals_and_native_bank():
    reg, domain = model()
    edges = [0., 3., 30., 300., domain.rho_max]
    rule = (9, 8, .125)
    table = tangent(reg, domain, edges, rule)
    expected = np.zeros(len(reg.weights))
    count = 8
    bank = reg.coherent(count, 72821)
    annuli = []
    for xy, area in earth_cells(domain, edges, rule[0], rule[1], 8., rule[2]):
        law = reg.distribution(xy)
        expected += np.exp(law.means + law.variances/2.) @ area * 1.e-5
        annuli.append((np.exp(bank(xy)) @ area * 1.e-5).ravel())
    np.testing.assert_allclose(table.expected_km3, expected, rtol=1.e-10)
    fields = legacy(reg, count)
    np.testing.assert_allclose(quadrature(reg, fields, domain, edges, rule),
                               np.column_stack(annuli), rtol=1.e-11)


def test_stratified_sampling_preserves_posterior_mass_and_independence():
    reg, _ = model()
    a, b, c = (stratified(reg, 512, k) for k in [0, 0, 1])
    np.testing.assert_array_equal(a.beta, b.beta)
    np.testing.assert_array_equal(a.shape, b.shape)
    assert not np.array_equal(a.beta, c.beta)
    for g in reg.groups:
        drawn = a.design[:, 0] == g.design[0]
        assert drawn.sum() == 512
        assert a.weights[drawn].sum() == pytest.approx(reg.weights[g.index].sum())
        # The stratified transport CDF differs by at most one draw in each prefix.
        observed = np.bincount(a.shape[drawn], minlength=len(g.shape)) / drawn.sum()
        expected = reg.weights[g.index]/reg.weights[g.index].sum()
        assert np.max(np.abs(np.cumsum(observed - expected))) <= 1./drawn.sum() + 1.e-15
    with pytest.raises(ValueError):
        stratified(reg, 0, 1)


def test_archived_enco_upper_rank_sensitivity():
    """Keep every draw's weight and the sample size fixed, including at both cutoffs."""
    root = Path(__file__).resolve().parents[1]
    study = root / "comparisons/wrapped-angular-covariance/enco-tail"
    packet = json.loads((study / "stratified.json").read_bytes())["packet"]
    raw = (root / "eruptions/mocho-enco/results/wrapped-angular-covariance/earth-integrals.json").read_bytes()
    assert sha256(raw).hexdigest() == packet["earth_integrals_sha256"]
    data = json.loads(raw)
    joint = data["joint_volume"]
    draws = np.array(joint["final_draws_km3"])
    assert draws.shape == (2, 65536) and joint["probabilities"][-1] == .975
    assert np.quantile(draws, .975) == pytest.approx(packet["reported_quantiles_km3"][-1], rel=1e-12)
    area = data["rules"][-1]["earth_area_km2"]
    planet = area * np.sqrt(area / (4*np.pi)) / 3

    def minimum(sample, count):
        # Shift the two adjacent ranks together. Check by directly replacing the
        # largest values with the original minimum and running the archived rule.
        ordered = np.sort(sample, axis=None)
        rank, weight = divmod(39 * (ordered.size - 1), 40)
        assert 0 <= count <= rank
        low, high = ordered[rank-count:rank-count+2]
        bound = ((40-weight)*low + weight*high) / 40
        ordered[ordered.size-count:] = ordered[0]
        assert np.quantile(ordered, .975, method="linear") == pytest.approx(bound, rel=1e-12)
        return bound

    assert minimum(draws, 0) == pytest.approx(3094.98085401, abs=1e-8)
    for cutoff, count, floor in ((planet, 431, 1774.51192033), (10000, 2685, 267.44942985)):
        assert np.count_nonzero(draws > cutoff) == count
        assert minimum(draws, count) == pytest.approx(floor, abs=1e-8)
    for sample, floor in zip(draws, (260.45064494, 279.18375479), strict=True):
        assert minimum(sample, np.count_nonzero(sample > 10000)) == pytest.approx(floor, abs=1e-8)
    assert np.quantile(np.minimum(draws, planet), .975) == np.quantile(draws, .975)
    assert np.count_nonzero(draws > 100) == 7493
    assert minimum(draws, 4215) == pytest.approx(100.01799576, abs=1e-8)
    assert minimum(draws, 4216) == pytest.approx(99.99847067, abs=1e-8)

    # Bound the change between budgets using the coarser rule at both stages.
    previous, final = joint["refinement"][-2:]
    assert [2*s["regional_draws_per_population"] for s in (previous, final)] == [32768, 131072]
    error = "maximum_field_quadrature_relative_difference"
    last_min = final["quantiles_km3"][-1] * (1-final[error])
    prior_max = previous["quantiles_km3"][-1] * (1+previous[error])
    assert last_min/prior_max - 1 == pytest.approx(.21533515221, abs=1e-10)


def test_weighted_quantile_and_replicate_pooling():
    np.testing.assert_array_equal(quantile([9., 1., 5.], [1., 3., 4.], [0., .375, .5, 1.]), [1., 1., 5., 9.])
    for weights in ([-1., 2.], [0., 1.], [np.nan, 1.]):
        with pytest.raises(ValueError):
            quantile([1., 2.], weights)
    row = np.array([[.99, 3., 2., .01], [.01, 48., 1.e6, .95]])
    result = combined([row, row, row])
    np.testing.assert_allclose(result["weighted_quantiles_km3"], 2.)
    np.testing.assert_allclose(result["jackknife_log_standard_errors"], 0., atol=1.e-15)
    assert sum(result["upper_tail_core_fractions"].values()) == pytest.approx(1.)
    with pytest.raises(ValueError):
        combined([row, row])


def test_small_expected_weight_cannot_hide_an_underflowed_moment():
    from scipy.special import logsumexp

    domain = EarthDomain.wgs84(-32.)
    data = toy_data()
    full, logw = condition_all(replace(data, xy=data.xy*5.), domain, CROSSWIND_POLAR,
                               scales=(3., 48.), noises=(.55,), geometries=((1., 2.),),
                               archives=((0., 1., 1.),))
    assert np.isfinite(logw).all() and np.any(full.weights == 0.)
    tab = tangent(full, domain, [0., 3., 30., 300., domain.rho_max], (9, 8, .125))
    log_mean = logsumexp(logw + np.log(tab.expected_km3))
    assert np.log(np.dot(full.weights, tab.expected_km3)) == pytest.approx(log_mean)


@pytest.mark.parametrize("mode", [CROSSWIND_POLAR, LOCAL_DIRECTION, NORMALIZED_TRANSPORT])
def test_wedge_lower_bound_covers_every_sampled_log_mean(mode):
    from benchmarks.wrapped_angular.enco_screen import wedge_log_floor, wedge_bound
    from src.empirical_isopach.models.wrapped_angular.geometry import basis, transported_mean

    domain = EarthDomain.wgs84(-32.)
    theta = np.arange(24) * np.pi / 12.
    obs = Observations(
        xy=5.*np.column_stack((np.sin(theta), np.cos(theta))), log_value=3.+np.sin(theta),
        censored=np.zeros(24, bool), log_sd=np.full(24, .1), row_ids=np.arange(24),
    )
    reg, _ = condition_all(obs, domain, mode, scales=(3., 48., 192.), noises=(.55,),
                           geometries=((1., 2.),), archives=((0., 1., 1.),))
    assert reg.continuation.mode == mode
    assert bool(reg.continuation.support) == (mode != CROSSWIND_POLAR)
    r0, r1, angle = 800., 900., np.deg2rad(.5)
    for g in reg.groups:
        # Shape-specific wedges at both edges and in their interior, repeated
        # across all transport classes and all sixteen downwind bearings.
        bearing = np.asarray(SHAPES)[g.shape % len(SHAPES), 2]
        theta, index = np.unique(bearing, return_inverse=True)
        lower = wedge_log_floor(g, r0, r1, angle, reg.continuation.support, mode)
        for f in (0., .45, 1.):
            xy = ((r0 + f*(r1-r0)) *
                  np.column_stack([reg.axis*np.sin(theta + (2*f-1)*angle),
                                   np.cos(theta + (2*f-1)*angle)/reg.axis]))
            mean = transported_mean(xy, reg.axis, g.design[0], reg.continuation)
            terms = basis(xy, reg.axis, *g.design, reg.covariance, reg.continuation)
            exact = mean[g.shape, index] + np.einsum("ij,ij->i", g.beta, terms[index])
            assert (exact >= lower - 1.e-10).all()
    with np.errstate(divide="ignore"):
        logw = np.log(reg.weights)
    result = wedge_bound(reg, logw, domain)
    assert 0 < result["largest_term"]["contribution_floor_km3"] <= result["expectation_floor_km3"]
    with pytest.raises(ValueError):
        wedge_bound(reg, logw, domain, r0=0.)


def test_bernoulli_kl_limits_cover_nonidentical_probability_bins():
    from benchmarks.wrapped_angular.enco_draws import chernoff_interval

    # Exact distribution of a sum of non-identically distributed indicators.
    p = np.linspace(.005, .97, 50)**2
    mass = np.array([1.])
    for v in p:
        mass = np.convolve(mass, [1-v, v])
    for risk in (.1, .01, .0001):
        bounds = np.array([chernoff_interval(k, len(p), -np.log(risk)) for k in range(len(mass))])
        assert mass[bounds[:, 0] > p.mean()].sum() <= risk
        assert mass[bounds[:, 1] < p.mean()].sum() <= risk
        assert (np.diff(bounds, axis=0) >= 0.).all()
        assert bounds[0, 1] == pytest.approx(1.-risk**(1./len(p)))
        assert bounds[-1, 0] == pytest.approx(risk**(1./len(p)))


def test_cdf_inversion_brackets_known_uniform_quantiles():
    from benchmarks.wrapped_angular.enco_draws import sampling_ranges, QUANTILES

    u = np.arange(1, 4097) / 4097
    fields = np.column_stack((np.ones(len(u)), np.where(u < .5, 12., 48.), u))
    for q, (lo, hi) in zip(QUANTILES, sampling_ranges(fields), strict=True):
        assert 0. < lo < q < hi <= 1.
    scarce = sampling_ranges(fields[:10])
    assert scarce[0][0] == 0. and scarce[-1][1] is None
    fields[0, 0] *= 2.
    with pytest.raises(ValueError, match="equal weights"):
        sampling_ranges(fields)


def test_planar_reweighting_and_refitted_log_means_match_direct_conditioning():
    from benchmarks.wrapped_angular.enco_screen import exchange_rows, normalization_check
    from src.empirical_isopach.models.wrapped_angular.geometry import basis, transported_mean

    settings = dict(scales=(3., 48., 192.), noises=(.55,), geometries=((1., 2.),),
                    archives=((0., 1., 1.),))
    domain = EarthDomain.wgs84(-32.)
    old = condition_all(toy_data(), domain, CROSSWIND_POLAR, **settings)
    new = condition_all(toy_data(), domain, NORMALIZED_TRANSPORT, **settings)
    check = normalization_check(old, new, domain)
    assert check["max_log_weight_error"] < 1.e-9
    assert check["max_coefficient_mean_error"] < 1.e-10
    assert 0. < check["total_variation"] < 1.
    locations = np.array([[0., 0.], [30., 10.], [400., 500.], [-1000., 0.]])
    # For exact point data and matching likelihood settings, subtracting D
    # from a shape changes the refitted mean by -(D/4) times B C e0.
    field = old[0]
    for g, h in zip(field.groups, new[0].groups, strict=True):
        shift = shape_parameters(g.shape, g.design[0])[-1]/4.
        design = basis(locations, field.axis, *g.design, field.covariance, field.continuation)
        before, after = [transported_mean(locations, field.axis, g.design[0], r.continuation)
                         for r in (field, new[0])]
        actual = (after-before)[g.shape] + (h.beta-g.beta) @ design.T
        expected = -shift[:, None]*(design @ g.covariance[:, 0])[None, :]
        np.testing.assert_allclose(actual, expected, atol=1.e-10)
    rule = (8, 8, .125)
    edges = [0., 3., 30., 300., domain.rho_max]
    weights = {r.continuation.mode: w for r, w in (old, new)}
    laws = {(r.continuation.mode, rule): tangent(r, domain, edges, rule) for r, _ in (old, new)}
    cross = list(exchange_rows(weights, laws, domain))
    assert len(cross) == 4
    for row in cross:
        comp = laws[row["conditional_law"], rule]
        ww = np.exp(weights[row["weight_source"]])
        assert np.dot(comp.expected_km3, ww) == pytest.approx(row["expectation_km3"])


@pytest.mark.parametrize("mode", [NORMALIZED_TRANSPORT, TAPERED_ADVECTION])
def test_upper_envelope_bounds_inner_and_exterior_log_moments(mode):
    from benchmarks.wrapped_angular.enco_screen import moment_ceiling, residual_norm
    from src.empirical_isopach.models.wrapped_angular.geometry import basis, transported_mean

    domain = EarthDomain.wgs84(-32.)
    settings = dict(scales=(3., 192.), noises=(.55,), geometries=((1., 2.), (2., 1.)),
                    archives=((0., 1., 1.),))
    field, logw = condition_all(toy_data(), domain, mode, **settings)
    rho = np.r_[0., field.continuation.inner_radius_km/2., np.geomspace(.05, domain.rho_max, 121)]
    angle = np.arange(len(rho))*2.4
    xy = rho[:, None]*np.column_stack([np.sin(angle)*field.axis, np.cos(angle)/field.axis])
    for g in field.groups:
        b = basis(xy, field.axis, *g.design, field.covariance, field.continuation)
        cap = residual_norm(g.design, field.continuation.support)
        assert np.max(np.linalg.norm(b[:, 1:], axis=1)) <= cap
        c = g.covariance
        np.testing.assert_array_less(np.linalg.eigvalsh(c), 1.+1.e-10)
        actual = transported_mean(xy, field.axis, g.design[0], field.continuation)[g.shape]
        actual += g.beta @ b.T + .5*np.sum((b @ c)*b, axis=1)
        shift = np.linalg.norm(g.beta[:, 1:]+4.*c[1:, 0], axis=1)
        correction = 4.*g.beta[:, 0]+8.*c[0, 0]+cap*shift+.5*cap**2
        upper = np.log(100.)-np.log1p((rho/g.design[0])**2)+correction[:, None]
        assert np.all(actual <= upper)
    grid = tangent(field, domain, [0., 3., 30., 300., domain.rho_max], (8, 8, .125))
    assert (grid.weight @ grid.expected_km3) < moment_ceiling(field, logw, domain)
    with pytest.raises(ValueError, match="original transport"):
        old, oldw = condition_all(toy_data(), domain, CROSSWIND_POLAR, **settings)
        moment_ceiling(old, oldw, domain)
