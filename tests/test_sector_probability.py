"""Independent product quadrature and limiting checks on the continuum bounds."""
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr, roots_legendre

from benchmarks.wrapped_angular.sector_probability import (
    ANGLES, Sector, best_bounds, mean_basis, mean_transport_floor, sector_bounds, tail_floor, validate,
)
from src.empirical_isopach.models.wrapped_angular.field import Coefficients, RegionalField
from src.empirical_isopach.models.wrapped_angular.geometry import (
    SHAPES, CROSSWIND_POLAR, LOCAL_DIRECTION, NORMALIZED_TRANSPORT, TAPERED_ADVECTION,
    Continuation, basis, transported_mean,
)


def integration_points(sector, bearing, axis):
    lr, wr = roots_legendre(36)
    lt, wt = roots_legendre(24)
    r = sector.start + (lr + 1) * (sector.end - sector.start) / 2.
    angles = bearing + lt * sector.half
    weights = np.outer(wr * r, wt) * (sector.end - sector.start) * sector.half / 2.
    xy = np.column_stack([(r[:, None] * np.sin(angles)*axis).ravel(),
                          (r[:, None] * np.cos(angles)/axis).ravel()])
    assert weights.sum() == pytest.approx(sector.area, rel=1.e-13)
    return xy, weights.ravel()/sector.area


@pytest.mark.parametrize("mode,support,design,sector", [
    (CROSSWIND_POLAR, 0., (192., 2., 2.), Sector(400., 1000., 9.)),
    (LOCAL_DIRECTION, .99, (48., 1., 1.), Sector(4., 15., 35.)),
    (NORMALIZED_TRANSPORT, 0., (3., .3, 1.), Sector(50., 200., .2)),
    (TAPERED_ADVECTION, .5, (192., .9, 2.), Sector(11700., 12700., 85.)),
])
def test_sector_encloses_independent_area_means(mode, support, design, sector):
    continuation = Continuation(mode, 1., tuple(np.arange(16)/15.), support)
    k, axis = 11, 1.001
    xy, weights = integration_points(sector, ANGLES[k], axis)
    design_rows = basis(xy, axis, *design, "wrapped", continuation)
    actual = weights @ design_rows
    centre, error = mean_basis(sector, design, support, 1024)
    assert np.all(np.abs(actual - centre[k]) <= error[k] + 2.e-11)
    means = transported_mean(xy, axis, design[0], continuation) @ weights
    floor = mean_transport_floor(sector, design[0], 1024, mode)
    relevant = np.tile(np.array(SHAPES)[:, 2] == ANGLES[k], 3)
    assert np.all(floor[relevant] <= means[relevant])
    # Compare to the Gaussian law for the numerically integrated sector log.
    shapes = np.flatnonzero(relevant)[[2, 10, 24, 34]]
    rng = np.random.default_rng(120209)
    dim = len(actual)
    z = rng.normal(size=(dim, dim)) / np.sqrt(4.*dim)
    cov = z @ z.T + .04*np.eye(dim)
    beta = rng.normal(size=(len(shapes), dim))
    group = Coefficients(design, np.arange(len(shapes)), shapes, beta, cov)
    regional = RegionalField(axis, np.full(len(shapes), 1./len(shapes)), [group], "wrapped", continuation)
    mu = means[shapes] + beta @ actual + log(1.e-5 * sector.area)
    sd = np.sqrt(actual @ cov @ actual)
    thresholds = np.exp(np.clip(mu, -350, 350))
    bound = sector_bounds(regional, sector, thresholds, 1024)
    comparison = ndtr((mu[:, None] - np.log(thresholds))/sd)
    assert np.all(bound <= comparison + 2.e-12)
    mixed = best_bounds(regional, thresholds, 1024, [(sector.start, sector.end, sector.half_degrees)]*2)[0]
    np.testing.assert_allclose(mixed, bound.mean(axis=0))


def test_gaussian_tail_uses_opposite_extremes_for_opposite_margins():
    diff = np.array([-3., -1., 1., 3., 0.])
    prob = tail_floor(diff, np.array([0., .5, .5, 1., 0.]), np.array([3., 3., 2., 2., 0.]))
    np.testing.assert_allclose(prob, [0., ndtr(-2.), ndtr(.5), ndtr(1.5), 0.])
    ties = tail_floor(np.zeros(2), np.array([0., 1.]), np.array([2., 2.]))
    np.testing.assert_array_equal(ties, [0., .5])
    for args in [(0, 2, 30), (1, 2, 90), (1, 1, 10), (50, 13000, 10)]:
        with pytest.raises(ValueError):
            Sector(*args)


def test_subdivision_tightens_the_variance_and_transport_enclosures():
    sector = Sector(300., 1200., 10.)
    args = (sector, (48., 2., 1.), .54)
    c1, e1 = mean_basis(*args, 16)
    c2, e2 = mean_basis(*args, 64)
    assert np.all(c1 - e1 <= c2 - e2 + 1.e-13)
    assert np.all(c1 + e1 >= c2 + e2 - 1.e-13)
    t1 = mean_transport_floor(sector, 48., 16)
    t2 = mean_transport_floor(sector, 48., 64)
    assert np.min(t2 - t1) > 0.


def test_reject_malformed_component_laws_and_survey_boundaries():
    weights = np.array([.4, .6 + 9.e-11])
    cont = Continuation(CROSSWIND_POLAR, 70., (1.,) * 16)
    g = Coefficients((3., 1., 1.), np.arange(2), np.arange(2), np.zeros((2, 2)), np.eye(2))
    reg = RegionalField(1., weights, [g], "wrapped", cont)
    assert validate(reg).sum() == pytest.approx(1., abs=1.e-15, rel=0.)
    with pytest.raises(ValueError, match="No sector"):
        best_bounds(reg, [1.], candidates=[(50., 500., 2.)])
    with pytest.raises(ValueError, match="inner continuation"):
        sector_bounds(reg, Sector(50., 500., 2.), [1.], 20)
    g.shape[1] = 3*len(SHAPES)
    with pytest.raises(ValueError, match="label"):
        validate(reg)
    g.shape[1] = 0
    g.index[0] = 1
    with pytest.raises(ValueError, match="once"):
        validate(reg)
    g.index[0] = 0
    g.covariance[0, 0] = -1.e-9
    with pytest.raises(ValueError, match="covariance"):
        validate(reg)
    g.covariance[0, 0] = 1.e-9
    g.covariance[0, 1] = 1.e-14
    with pytest.raises(ValueError, match="covariance"):
        validate(reg)


@pytest.mark.parametrize("stage,rows", [("retained", 60), ("full", 4)])
def test_frozen_sector_receipts_conserve_probability_and_refine(stage, rows):
    root = Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance"
    folder = root / "continuous-volume"
    df = pd.read_csv(folder / f"{stage}.csv")
    detail = pd.read_csv(folder / f"{stage}-contributions.csv")
    archive = pd.read_csv(root / "enco-tail/posterior-tails.csv")
    reference = archive.drop_duplicates("slug").set_index("slug")
    assert len(df) == rows
    assert not df.duplicated(["slug", "mode", "cells"]).any()
    assert not detail.duplicated(["slug", "mode", "cells", "level", "start_km", "end_km", "half_degrees"]).any()
    assert (df.minimum_eigenvalue > 0.).all() and df.maximum_asymmetry.eq(0.).all()
    assert np.array_equal(df.sectors, np.where(df.slug == "aso-4", 20, 24))
    assert df.posterior.eq(stage).all()
    if stage == "retained":
        assert set(df.slug) == set(reference.index)
    else:
        assert df.components.eq(225792).all()
    assert (detail.contribution >= detail.largest_term).all()
    assert set(detail.slug) == {"mocho-enco", "vesuvius-pollena-472"}
    by_sector = detail.groupby(["slug", "mode", "cells", "level"]).contribution.sum()
    for (slug, mode), sub in df.groupby(["slug", "mode"]):
        assert sub.input_sha256.eq(reference.loc[slug, "input_sha256"]).all()
        values = sub.sort_values("cells").filter(like="probability_floor_").to_numpy()
        assert ((values >= 0.) & (values <= 1.)).all()
        assert np.all(np.diff(values, axis=1) <= 0.)
        assert np.all(np.diff(values, axis=0) >= 0.)
        if slug in set(detail.slug):
            for r in sub.itertuples():
                for level in ("1e4", "1e6", "planet"):
                    bound = getattr(r, "probability_floor_" + level)
                    assert by_sector[slug, mode, r.cells, level] == pytest.approx(bound, abs=0., rel=1.e-10)
    baseline = df[(df.cells == 4096) & (df["mode"] == CROSSWIND_POLAR)].set_index("slug")
    assert .002413 < baseline.loc["mocho-enco", "probability_floor_planet"] < .002415
    assert 1.39e-6 < baseline.loc["vesuvius-pollena-472", "probability_floor_planet"] < 1.40e-6
