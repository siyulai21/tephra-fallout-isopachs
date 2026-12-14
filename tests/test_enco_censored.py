"""Independent Gaussian integration and point controls for bounded-survey floors."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import log_ndtr, ndtr

from benchmarks.wrapped_angular.enco_censored import (
    bounds, event_box, marginal_log_mass, shared_positions,
)
from benchmarks.wrapped_angular.enco_screen import condition_all, moment_ceiling, wedge_bound
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, NORMALIZED_TRANSPORT, TAPERED_ADVECTION,
)

SETTINGS = dict(scales=(3., 192.), noises=(.55,), geometries=((1., 1.),), archives=((.5, 30., 1.),))


def probability(mu, chol, lo, hi):
    """Integrate over the first event, with the second conditionally univariate."""
    def integrand(z):
        second = mu[1]+chol[1, 0]*z
        chance = ndtr((hi[1]-second)/chol[1, 1])-ndtr((lo[1]-second)/chol[1, 1])
        return np.exp(-z*z/2.)*chance/np.sqrt(2.*np.pi)

    value, error = quad(integrand, (lo[0]-mu[0])/chol[0, 0], (hi[0]-mu[0])/chol[0, 0],
                        epsabs=1.e-14, epsrel=1.e-12)
    assert error <= 1.e-11
    return value


@pytest.mark.parametrize("coupling", [-.85, 0., .9])
@pytest.mark.parametrize("first", [-np.inf, -.5])
def test_dependent_probability_and_exponential_tilt(coupling, first):
    lo, hi = np.array([first, -.7]), np.array([.8, .3])
    means = np.array([[0., 0.], [-1., .3], [.9, -.8], [1.5, 1.5]])
    chol = np.array([[.8, 0.], [coupling, .7]])
    box = event_box(means, chol, lo, hi)
    assert np.all(box.centre-box.width/2. >= lo)
    assert np.all(box.centre+box.width/2. <= hi)
    np.testing.assert_allclose(means + box.z @ chol.T, box.centre, atol=1.e-15)
    c = np.array([.7, -.45])
    cov = chol @ chol.T
    for j, mean in enumerate(means):
        true = probability(mean, chol, lo, hi)
        assert np.exp(box.log_floor[j]) <= true + 1.e-14
        assert true <= np.exp(box.log_ceiling[j]) + 1.e-14
        weighted = np.exp(c @ mean+.5*c @ cov @ c)*probability(mean + cov @ c, chol, lo, hi)
        assert np.exp(box.log_floor[j]+c @ box.centre[j]) <= weighted + 1.e-14


def test_rare_and_missing_events_stay_on_log_scale():
    lo, hi = np.array([-np.inf, 50.]), np.array([-60., 51.])
    expected = log_ndtr(np.array([-60., -50.]))
    result = marginal_log_mass(np.zeros((1, 2)), np.ones(2), lo, hi)
    np.testing.assert_allclose(result[0], expected, atol=1.e-10)
    box = event_box(np.zeros((1, 2)), np.eye(2), lo, hi)
    assert box.log_floor[0] <= expected.sum() <= box.log_ceiling[0]
    empty = event_box(np.empty((3, 0)), np.empty((0, 0)), np.array([]), np.array([]))
    np.testing.assert_array_equal(empty.log_floor, np.zeros(3))
    with pytest.raises(ValueError):
        event_box(np.zeros((1, 2)), np.eye(2), hi, lo)


def survey():
    return Observations(
        xy=[[1., 3.], [1., 3.], [1., 3.], [4., 1.], [8., 0.]],
        log_value=[.2, .2, 1., 1., -.3], log_sd=[.1, .1, .12, 0., .1],
        censored=[False, False, True, False, True], lower_censored=[False]*4+[True],
        interval_log_upper=[np.nan]*4+[.1], row_ids=[3, 4, 6, 10, 11],
    )


@pytest.mark.parametrize("mode", [CROSSWIND_POLAR, NORMALIZED_TRANSPORT, TAPERED_ADVECTION])
def test_point_limit_preserves_original_wedge_and_whole_disk_ceiling(mode):
    data = survey()
    data = data.subset(~data.censored)
    domain = EarthDomain.wgs84(23.)
    full, logw = condition_all(data, domain, mode, **SETTINGS)
    result = bounds(data, domain, mode, **SETTINGS)
    assert abs(result["log_event_floor"]) < 1.e-12
    assert abs(result["log_event_ceiling"]) < 1.e-12
    assert result["bands_floor_km3"] >= result["reference_floor_km3"]
    if mode != TAPERED_ADVECTION:
        ref = wedge_bound(full, logw, domain)
        assert result["reference_log_floor_km3"] == pytest.approx(ref["log_expectation_floor_km3"])
    if mode != CROSSWIND_POLAR:
        assert result["ceiling_km3"] == pytest.approx(moment_ceiling(full, logw, domain))


def test_coincident_rows_and_event_order():
    data = survey()
    shared = shared_positions(data)
    assert shared == [dict(rows=[3, 4, 6], bounds=[6], repeated_numeric_row=True)]
    domain = EarthDomain.wgs84(23.)
    a = bounds(data, domain, CROSSWIND_POLAR, **SETTINGS)
    b = bounds(data.subset([3, 2, 4, 0, 1]), domain, CROSSWIND_POLAR, **SETTINGS)
    assert a == b
    assert a["log_event_floor"] < a["log_event_ceiling"] < 0.
    assert a["bands_floor_km3"] >= a["reference_floor_km3"] > 0.
    with pytest.raises(ValueError, match="reported lower"):
        bounds(replace(data, interval_log_upper=[np.nan]*5), domain, CROSSWIND_POLAR, **SETTINGS)


def test_joint_bound_receipts_match_archived_points_and_observation_hashes():
    import json
    from pathlib import Path
    import pandas as pd

    from benchmarks.wrapped_angular.enco_censored import CASES, CONTROLS, CANDIDATES

    study = Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance"
    root = study / "enco-censored"
    positions = json.loads((root / "shared-positions.json").read_text())
    table = pd.read_csv(root / "bounded-surveys.csv")
    previous = pd.read_csv(study / "enco-tail/point-wedges.csv").set_index("slug")
    hashes = pd.read_csv(study / "enco-tail/posterior-tails.csv").groupby("slug").input_sha256.first()
    norm = json.loads((study / "enco-tail/normalization.json").read_text())
    assert set(positions) == set(table.slug) == set(CASES+CONTROLS)
    assert (table.components == 225792).all()
    assert ((table.log_event_floor <= table.log_event_ceiling) & (table.log_event_ceiling <= 0.)).all()
    assert (table.largest_band_term_log_km3 <= table.bands_log_floor_km3).all()
    assert ((table.bands_floor_km3 >= table.reference_floor_km3) & (table.reference_floor_km3 > 0.)).all()
    for label in ("reference", "bands"):
        np.testing.assert_allclose(np.log(table[label+"_floor_km3"]), table[label+"_log_floor_km3"],
                                   rtol=1.e-10, atol=1.e-10)
    for slug, rows in table.groupby("slug"):
        assert (rows.input_sha256 == hashes[slug]).all()
        assert (rows.shared_coordinates == len(positions[slug])).all()
        assert not positions[slug]
        assert len(rows) == 3
        archive = rows[~rows["mode"].isin(CANDIDATES)].iloc[0]
        candidates = rows[rows["mode"].isin(CANDIDATES)].set_index("mode")
        assert set(candidates.index) == set(CANDIDATES)
        assert (candidates.ceiling_km3 >= candidates.bands_floor_km3).all()
        if slug in CONTROLS:
            assert (rows.log_event_floor == 0.).all() and (rows.log_event_ceiling == 0.).all()
            assert archive.reference_floor_km3 == pytest.approx(previous.loc[slug].expectation_floor_km3,
                                                                rel=1.e-9)
        else:
            assert 1 <= archive.intervals + archive.upper_only <= 8
        if slug == "mocho-enco":
            for mode, key in zip(CANDIDATES, ("normalized", "tapered"), strict=True):
                assert candidates.loc[mode].ceiling_km3 == pytest.approx(norm[key+"_ceiling_km3"], rel=1.e-9)
