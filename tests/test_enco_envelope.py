"""Pointwise and integrated checks for the all-component Earth envelope."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

from benchmarks.wrapped_angular.enco_envelope import (
    basis_ranges, envelope, log_ceiling, max_cos, mesh, posterior_bounds, transport_ceiling,
)
from benchmarks.wrapped_angular.enco_pirehueico import rectangular_log_mass
from benchmarks.wrapped_angular.enco_tilt import Conditional, grouped
from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.core.likelihood import interval_log_probability
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, NORMALIZED_TRANSPORT, TAPERED_ADVECTION, Continuation, basis, transported_mean,
)


@pytest.mark.parametrize("half", [.02, .35, 1.5])
def test_wrapped_angular_bounds_include_signed_interior_extrema(half):
    center = np.linspace(-10.*np.pi, 10.*np.pi, 801)
    actual = np.cos(center[:, None]+np.linspace(-half, half, 45))
    assert (actual <= max_cos(center, half)[:, None]+1.e-14).all()
    assert (actual >= -max_cos(center-np.pi, half)[:, None]-1.e-14).all()
    assert max_cos(.9*half+2.*np.pi, half) == 1.


@pytest.mark.parametrize("mode", [NORMALIZED_TRANSPORT, TAPERED_ADVECTION])
@pytest.mark.parametrize("scale,power,support,inner", [(3., 1., 0., 0.), (192., 2., .93, 11.5)])
def test_basis_and_transport_controls_at_poles_inner_disk_and_cell_edges(mode, scale, power, support, inner):
    domain = EarthDomain.wgs84(-51.)
    grid = mesh(domain, inner, 0)
    cont = Continuation(mode, inner, tuple(np.linspace(0., 1., 16)), support)
    design = (scale, 2., power)
    center, error = basis_ranges(grid, design, cont)
    ceiling = transport_ceiling(grid, scale, cont)
    # Include each angular cell and both sides of the inner transition.
    chosen = np.unique(np.r_[0:grid.count, len(grid.low)-grid.count:len(grid.low),
                             np.arange(len(grid.low))[::7]])
    for step in (0., .46, 1.):
        r = grid.low[chosen]*(1.-step)+grid.high[chosen]*step
        for spin in (-1., .13, 1.):
            a = grid.theta[chosen]+grid.half*spin
            xy = np.column_stack((domain.axis_scale*r*np.sin(a), r*np.cos(a)/domain.axis_scale))
            B = basis(xy, domain.axis_scale, *design, "wrapped", cont)
            assert np.all(np.abs(B-center[chosen]) <= error[chosen])
            mean = transported_mean(xy, domain.axis_scale, scale, cont)
            assert np.all(mean.T <= ceiling[chosen])
    fine = mesh(domain, inner, 1)
    np.testing.assert_array_equal(grid.edges, fine.edges[::2])
    assert fine.count == 2*grid.count
    assert np.isclose(grid.area.sum(), np.pi*domain.rho_max**2)
    with pytest.raises(ValueError):
        transport_ceiling(grid, scale, Continuation(CROSSWIND_POLAR, inner, (0.,)*16))


def test_finite_box_expectation_envelope_against_shifted_trivariate_integration():
    rng = np.random.default_rng(18479)
    g = Conditional(
        (3., 1., 1.), np.zeros(3), rng.normal(size=(3, 4)), np.eye(4)*.7,
        np.array([[.21, .08, -.2, .1], [-.12, .37, .03, .14], [.13, .04, .35, -.12]]),
        np.array([[0., .2, .4], [.6, .7, -.9], [-1.1, .2, -.21]]),
        np.array([[.5, 0., 0.], [-.28, .38, 0.], [.11, .41, .55]]),
        np.array([-.4, -.6, .1]), np.array([.1, -.2, .4]))
    c, d = rng.normal(size=(8, 4)), rng.uniform(0., .2, (8, 4))
    p = posterior_bounds(g)
    cap = log_ceiling(c, d, p)
    for delta in (np.zeros_like(d), d, -d, d*rng.choice([-1., 1.], d.shape)):
        for j, w in enumerate(c+delta):
            tilted = g.mu + g.H @ g.T @ w
            mass = rectangular_log_mass(tilted, g.H @ g.H.T, g.lo, g.hi, 12)
            log_value = g.b @ w + .5*w @ g.C @ w + mass
            assert (log_value <= cap[j]+1.e-11).all()


@pytest.mark.parametrize("mode", [NORMALIZED_TRANSPORT, TAPERED_ADVECTION])
@pytest.mark.parametrize("bounded", [False, True])
def test_whole_reduced_model_against_direct_complete_disk_integration(mode, bounded):
    d = Observations(
        xy=[[2., 1.], [2., 1.], [7., 4.], [-8., 9.]],
        log_value=[.3, -.15, .7, -.6], log_sd=[.12, .1, .05, 0.], row_ids=np.arange(4),
        censored=[False, True, False, False], lower_censored=[False, True, False, False],
        reported_minimum=[False, False, True, False],
        interval_log_upper=[np.nan, .35, np.nan, np.nan])
    if not bounded:
        d = d.subset(~d.censored)
    domain = EarthDomain.wgs84(-39.)
    axis = domain.axis_scale
    settings = dict(scales=(48.,), noises=(.55,), geometries=((1., 1.),), archives=((.5, 30., 1.),))
    a, bands = envelope(d, domain, mode, 0, **settings)
    b, _ = envelope(d, domain, mode, 1, **settings)
    assert b["upper_km3"] <= a["upper_km3"]
    assert np.isclose(sum(x["upper_km3"] for x in bands), a["upper_km3"])
    continuation = Continuation.from_training(mode, d.xy, axis)
    g = next(grouped(d, domain, continuation, **settings))

    def event(u):
        if not bounded:
            return 0.
        return interval_log_probability((g.lo[0]-u)/g.H.item(), (g.hi[0]-u)/g.H.item())

    denom = logsumexp(g.loga + (event(g.mu[:, 0]) if bounded else 0.))
    total = 0.
    for xy, area in earth_cells(domain, [0., 3., 30., 300., domain.rho_max], 9, 24, 8.):
        B = basis(xy, axis, *g.design, "wrapped", continuation)
        prior = transported_mean(xy, axis, g.design[0], continuation)
        cond = prior + g.b @ B.T + .5*np.einsum("ij,ij->i", B @ g.C, B)
        if bounded:
            cond += event(g.mu + (g.H @ g.T @ B.T))
        total += np.dot(np.exp(logsumexp(cond+g.loga[:, None], axis=0)-denom), area*1.e-5)
    assert 0. < total < b["upper_km3"]
    if bounded:
        d.interval_log_upper[:] = np.nan
        with pytest.raises(ValueError):
            envelope(d, domain, mode, 0, **settings)


def test_published_disk_covers_all_cells_and_original_controls():
    root = Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance"
    disks = pd.read_csv(root / "enco-envelope/ceilings.csv")
    annuli = pd.read_csv(root / "enco-envelope/annuli.csv")
    event = pd.read_csv(root / "enco-censored/bounded-surveys.csv").set_index(["slug", "mode"])
    sectors = pd.read_csv(root / "continuous-volume/full.csv").set_index(["slug", "mode"])
    mesh_estimates = pd.read_csv(root / "enco-tail/enco-exchange.csv")
    archive = json.loads((root / "enco-tilt/pirehueico-checks.json").read_text())
    enco = "mocho-enco"
    assert set(disks.slug) == {enco, archive["slug"]}
    assert set(disks["mode"]) == {NORMALIZED_TRANSPORT, TAPERED_ADVECTION}
    assert len(disks) == 8 and len(annuli) == 4*(16+32)
    planet = 4./3.*np.pi*6371.007180918**3
    for (slug, mode), subset in disks.groupby(["slug", "mode"]):
        old = event.loc[slug, mode]
        assert list(subset.level) == [0, 1]
        assert (subset.input_sha256 == old.input_sha256).all()
        assert (subset.components == old.components).all() and old.components == 225792
        assert (subset.previous_ceiling_km3 == old.ceiling_km3).all()
        assert (subset.log_event_floor >= old.log_event_floor-1.e-9).all()
        assert (subset.log_event_ceiling <= old.log_event_ceiling+1.e-9).all()
        assert (subset.log_event_floor <= subset.log_event_ceiling).all()
        assert (subset.upper_km3 < old.ceiling_km3).all()
        np.testing.assert_allclose(subset.threshold_km3, planet, rtol=1.e-10)
        np.testing.assert_allclose(subset.upper_planet_probability, subset.upper_km3/planet, rtol=1.e-10)
        previous = None
        for r in subset.itertuples():
            bands = annuli[(annuli.slug == slug) & (annuli["mode"] == mode) & (annuli.level == r.level)]
            assert len(bands) == r.radial == 16*2**r.level and r.bearings == 32*2**r.level
            assert r.cells == r.radial*r.bearings and (bands.input_sha256 == r.input_sha256).all()
            low, high = bands.low_km.to_numpy(), bands.high_km.to_numpy()
            assert low[0] == 0. and r.inner_radius_km in low and (low < high).all()
            np.testing.assert_array_equal(low[1:], high[:-1])
            np.testing.assert_allclose(np.pi*high[-1]**2, r.area_km2, rtol=1.e-10)
            np.testing.assert_allclose(bands.upper_km3.sum(), r.upper_km3, rtol=1.e-10)
            if previous is not None:
                np.testing.assert_array_equal(low[::2], previous.low_km)
                split = bands.upper_km3.to_numpy().reshape(-1, 2).sum(axis=1)
                assert (split <= previous.upper_km3.to_numpy()*(1.+1.e-9)).all()
            previous = bands
        fine = subset.iloc[-1]
        if slug == enco:
            assert sectors.loc[slug, mode].input_sha256 == old.input_sha256
            assert sectors.loc[slug, mode].probability_floor_planet <= fine.upper_planet_probability
            assert fine.upper_planet_probability < sectors.loc[slug, CROSSWIND_POLAR].probability_floor_planet
            estimates = mesh_estimates[(mesh_estimates.conditional_law == mode) & (mesh_estimates.weight_source == mode)]
            assert len(estimates) == 2 and (estimates.expectation_km3 < fine.upper_km3).all()
            assert fine.upper_km3 < event.loc[slug, CROSSWIND_POLAR].bands_floor_km3
        else:
            assert archive["input_sha256"] == old.input_sha256
            assert fine.upper_km3 < 51318. < archive["initial_floor_km3"] < archive["tighter_floor_km3"]
