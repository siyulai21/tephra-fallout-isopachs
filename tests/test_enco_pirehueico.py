"""Scalar integration and identity checks for the Pirehueico subset audit."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from benchmarks.wrapped_angular.enco_ep import plan, regional
from benchmarks.wrapped_angular.enco_pirehueico import (
    independent_lead, joint_masses, partition, rectangular_log_mass,
)
from benchmarks.wrapped_angular.enco_tilt import grouped, make_sectors, sector_terms
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular.geometry import CROSSWIND_POLAR


def trivariate(mean, H, lo, hi):
    """Integrate the first two coordinates and the third conditional normal CDF."""
    def density(x):
        return np.exp(-.5*x*x)/np.sqrt(2.*np.pi)

    def outer(x):
        m = mean[1]+H[1, 0]*x

        def inner(y):
            t = mean[2]+H[2, 0]*x+H[2, 1]*y
            return density(y)*(ndtr((hi[2]-t)/H[2, 2])-ndtr((lo[2]-t)/H[2, 2]))

        return density(x)*quad(inner, (lo[1]-m)/H[1, 1], (hi[1]-m)/H[1, 1],
                               epsrel=1.e-12, epsabs=1.e-14)[0]

    return quad(outer, (lo[0]-mean[0])/H[0, 0], (hi[0]-mean[0])/H[0, 0],
                epsrel=1.e-12, epsabs=1.e-14)[0]


@pytest.mark.parametrize("coupling", [-.45, 0., .6])
def test_trivariate_gaussian_against_conditional_normal_integrals(coupling):
    H = np.array([[.4, 0., 0.], [coupling, .5, 0.], [.25, -.1, .6]])
    mu = np.array([[0., 0., .2], [.8, -.4, .9], [-1., 1., -.2]])
    lo, hi = np.array([-.1, -.5, -.3]), np.array([.2, -.2, .15])
    result = rectangular_log_mass(mu, H @ H.T, lo, hi, 12)
    direct = np.array([trivariate(m, H, lo, hi) for m in mu])
    np.testing.assert_allclose(np.exp(result), direct, rtol=1.e-10, atol=1.e-14)
    g = SimpleNamespace(H=H, lo=lo, hi=hi, mu=mu, loga=np.zeros(len(mu)))
    logs, crossing = joint_masses(g)
    assert crossing == 0. and np.all(logs[:, 1] <= result) and np.all(result <= logs[:, 2])
    with pytest.raises(ValueError):
        rectangular_log_mass(mu, H @ H.T, hi, lo, 4)


def test_partition_keeps_absent_latent_draws_separate_from_both_screens():
    work = SimpleNamespace(groups=[1, 2], continuation=SimpleNamespace(log_shape_prior=[1, 2, 3]),
                           selected=np.array([[0, 0], [0, 1], [1, 1], [1, 2]]))
    source = SimpleNamespace(parts=[(0, 1, {}), (1, 1, {}), (1, 2, {})])
    fit = SimpleNamespace(parts=[(0, 1, 4), (1, 2, 0), (0, 1, 2)])
    category, draws = partition(work, fit, source)
    np.testing.assert_array_equal(category, [[1, 3, 0], [0, 2, 3]])
    np.testing.assert_array_equal(draws, [[0, 2, 0], [0, 0, 1]])
    fit.parts.append((1, 0, 3))
    with pytest.raises(ValueError, match="both screens"):
        partition(work, fit, source)


def test_direct_conditional_schur_calculation_bounds_one_leading_sector(monkeypatch):
    settings = dict(scales=(48.,), noises=(.55,), geometries=((1., 2.),), archives=((.5, 30., 1.),))
    for key, value in settings.items():
        monkeypatch.setattr(regional, key.upper(), value)
    d = Observations(
        xy=[[1., 0.], [2., 1.], [-1., -1.], [2., 1.], [4., 0.]],
        log_value=[2., .1, -.2, .3, .8], log_sd=[.1, .2, .1, .1, .1],
        censored=[False, True, True, False, True], lower_censored=[False, True, True, False, True],
        interval_log_upper=[np.nan, .5, .1, np.nan, 1.2], row_ids=np.arange(5))
    domain = EarthDomain.wgs84(27.)
    work = plan(d, domain.vent_latitude, CROSSWIND_POLAR)
    g = next(grouped(d, domain, work.continuation, **settings))
    sectors = make_sectors(g.design, work.continuation, domain, 32, [100., 150.], [.5, 15.])
    values, _, _ = sector_terms(g, sectors, skip=False)
    k, i = np.unravel_index(np.argmax(values), values.shape)
    direct = [independent_lead(work, 0, i, sectors.regions[k], n) for n in (12, 24)]
    assert direct[0] == pytest.approx(direct[1], abs=1.e-9)
    assert values[k, i] <= direct[1]


def test_rare_boundary_layer_requires_the_recorded_quadrature_refinement():
    from src.empirical_isopach.core.likelihood import interval_log_probability

    H = np.eye(3)*.3
    g = SimpleNamespace(H=H, lo=np.zeros(3), hi=np.full(3, .4),
                        mu=np.array([[.2, .2, -38.]]), loga=np.zeros(1))
    audit = []
    logs, crossing = joint_masses(g, 0, audit)
    direct = interval_log_probability((g.lo-g.mu)/.3, (g.hi-g.mu)/.3).sum()
    assert crossing == 0. and len(audit) == 1
    assert logs[0, 4] < logs[0, 1]
    assert logs[0, 5] == pytest.approx(direct, rel=0., abs=1.e-9)


def test_published_pirehueico_subsets_reconcile_all_draws_and_enclosures():
    import json
    from pathlib import Path
    import pandas as pd

    path = Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance/enco-tilt"
    r = pd.read_csv(path / "pirehueico-subsets.csv")
    meta = json.loads((path / "pirehueico-checks.json").read_text())
    refined = pd.read_csv(path / "pirehueico-refinement.csv")
    assert r.components.sum() == 225792
    assert r.components[1:].sum() == meta["refined"] == 49850
    assert r.components[2:].sum() == meta["retained"] == 37249
    assert r.draws.sum() == meta["assignments"] == 8192
    assert list(r.category) == ["first-screen", "weight-floor", "no-draw", "sampled"]
    assert (r.draws[:3] == 0).all()
    np.testing.assert_allclose(r.mass_refined.sum(), 1., rtol=1.e-10)
    assert ((r.mass_lower <= r.mass_refined) & (r.mass_refined <= r.mass_upper)).all()
    np.testing.assert_allclose(r.mass_order4, r.mass_order8, rtol=1.e-6, atol=0.)
    np.testing.assert_allclose(r.mass_order8, r.mass_refined, rtol=1.e-10, atol=0.)
    for k in ("initial_floor_km3", "tighter_floor_km3"):
        assert r[k].sum() == pytest.approx(meta[k], rel=1.e-10)
    np.testing.assert_allclose(r.tighter_floor_km3/r.initial_floor_km3,
                               np.exp(-meta["log_evidence_shift"]), rtol=1.e-9)
    np.testing.assert_allclose(r.lead_order12_km3, r.lead_order24_km3, rtol=1.e-6)
    assert (r.lead_order24_km3 >= r.lead_floor_km3).all()
    assert len(refined) == meta["refined_integrals"] == 64
    assert (refined.order8 < refined.lower).all()
    assert ((refined.order64 >= refined.lower) & (refined.order64 <= refined.upper)).all()
    np.testing.assert_allclose(refined.order48, refined.order64, rtol=0., atol=1.e-8)
