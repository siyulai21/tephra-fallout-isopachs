"""Survey geometry, field continuity and conditioning of the sparse-flank candidate."""

from dataclasses import replace

import numpy as np
import pytest

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import registry
from src.empirical_isopach.models.wrapped_angular import geometry, packet
from src.empirical_isopach.models.wrapped_angular.field import Deposit, RegionalField
from src.empirical_isopach.models.wrapped_angular.flank import Flank


def rays(degrees, radius=1.):
    theta = np.deg2rad(degrees)
    return np.column_stack((np.sin(theta), np.cos(theta))) * np.asarray(radius).reshape(-1, 1)


def test_missing_distances_do_not_create_missing_bearings():
    bearings = np.arange(0, 360, 10)
    coast = rays(bearings, np.where(bearings < 180, 1., 40.))
    assert Flank.from_training(coast, 1.) is None
    assert Flank.from_training(np.zeros((1, 2)), 1.) is None
    data, meta = audited_data(resolve_dataset("tajogaite-2021"))
    domain = EarthDomain.wgs84(meta["vent_lonlat"][1])
    assert Flank.from_training(data.xy, domain.axis_scale) is None
    # A quadrant holdout of the same survey really does remove bearings.
    others = data.xy[(data.xy < 0).any(axis=1)]
    assert Flank.from_training(others, domain.axis_scale) is not None


def test_gap_across_north_duplicates_and_circular_symmetry():
    occupied = np.arange(75, 300, 15)
    sites = rays(occupied, 9.)
    a = Flank.from_training(sites, 1.)
    assert a == Flank.from_training(np.vstack((sites[::-1], sites[:1], [0., 0.])), 1.)
    repeated = Flank.from_training(np.vstack((sites, 2 * sites[:1])), 1.)
    np.testing.assert_allclose(a.deficit, repeated.deficit)
    b = Flank.from_training(rays(occupied + 15, 9.), 1.)
    angles = np.array([-1., 0., 1., 90., 180., 270.])
    amount, features = a.terms(rays(angles, 30.), residual=True)
    other, rotated = b.terms(rays(angles + 15, 30.), residual=True)
    np.testing.assert_allclose(other, amount)
    np.testing.assert_allclose(rotated, np.roll(features, 1, axis=1))
    assert amount[1] > amount[0] > amount[3] > amount[4] >= 0.
    assert amount[0] == pytest.approx(amount[2])
    sparse = Flank.from_training(np.vstack((sites, rays([0], 9.))), 1.)
    assert 0. < sparse.terms(rays([0], 30.))[0] < amount[1]


def test_only_directional_features_attenuated_and_unique_endpoints():
    sites = rays(np.arange(80, 300, 20), 8.)
    parent = geometry.Continuation.from_training(geometry.DEFAULT_CONTINUATION, sites, 1.)
    candidate = replace(parent, flank=Flank.from_training(sites, 1.))
    xy = rays([0, 0, 150, 180, 270], [0, 20, 20, 20, EarthDomain.wgs84(0).rho_max])
    amount, features = candidate.flank.terms(xy, residual=True)
    np.testing.assert_array_equal(amount[[0, -1]], 0.)
    np.testing.assert_array_equal(features[[0, -1]], 0.)
    means = [geometry.transported_mean(xy, 1., 12., c) for c in (parent, candidate)]
    np.testing.assert_allclose(means[1], means[0] - np.log(4.) * amount)
    old, new = (geometry.basis(xy, 1., 12., 2., 1., continuation=c) for c in (parent, candidate))
    start = 1 + len(geometry.BANDS)
    np.testing.assert_array_equal(new[:, :start], old[:, :start])
    np.testing.assert_allclose(new[:, start:old.shape[1]], old[:, start:] * (1 - amount[:, None]))
    np.testing.assert_allclose(new[:, old.shape[1]:], features)
    assert np.linalg.eigvalsh(new @ new.T).min() > -1.e-10


def test_identical_layout_can_support_thin_or_thick_flank(tmp_path):
    xy = np.vstack([rays(np.arange(80, 300, 20), r) for r in (5., 15.)] + [rays([0, 0], [5., 15.])])
    n = len(xy)
    readings = np.repeat([60., 20.], n//2 - 1)
    model = registry()["sparse-flank"]
    fields = []
    with using_numerics("accelerated"):
        for flank in ([6., 2.], [180., 60.]):
            data = Observations(xy, np.log(np.r_[readings, flank]), np.zeros(n, bool),
                                np.zeros(n), np.arange(n))
            fit = model.fit(data, 0.)
            assert sorted(fit.data.row_ids) == list(range(n))
            fields.append(fit)
        thin, thick = (np.exp(f.distribution(rays([0], 10.)).quantile(.5)[0]) for f in fields)
    assert fields[0].continuation == fields[1].continuation
    assert thin < 20 < thick
    deposit = Deposit(RegionalField.from_fit(fields[0]), None, None)
    with pytest.raises(ValueError, match="sparse"):
        packet.write(tmp_path / "posterior.npz", deposit, {})
    with pytest.raises(ValueError, match="minimum"):
        model.fit(replace(data, reported_minimum=np.arange(n) == 0).reported_bounds(), 0.)


def test_flank_contrasts_count_locations_and_keep_radii_comparable():
    from src.empirical_isopach.models.review import flank_contrasts

    # A repeated site straddling the north seam, five resolved peers,
    # and a thin far-field bed that should never enter their comparison.
    xy = rays([359, 359, 1, 90, 120, 180, 210, 260, 300, 325, 0],
              [10, 10, 10, 10, 10, 10, 10, 10, 40, 10, 0])
    values = np.log([1., 4., 3., 12., 8., 8., 10., 6., .1, 2., 12.])
    ids = np.arange(len(xy))
    data = Observations(xy, values, ids == 2, np.zeros(len(xy)), ids, reported_minimum=ids == 9)
    table = flank_contrasts(data, 1., sparse_fraction=1/3)
    assert table["off_vent_locations"] == 9
    row = next(q for q in table["measured_comparisons"] if 0 in q["row_ids"])
    assert row["row_ids"] == [0, 1] and row["sector_locations"] == 3 and row["sparse"]
    assert row["compared_locations"] == 5
    assert row["log_ratio"] == pytest.approx(np.log(2/8))
    assert all(set(q["row_ids"]).isdisjoint({2, 8, 9, 10}) for q in table["measured_comparisons"])
    assert flank_contrasts(data.subset(ids[::-1]), 1., sparse_fraction=1/3) == table
    with pytest.raises(ValueError, match="window"):
        flank_contrasts(data, 1., radius_ratio=.5)
