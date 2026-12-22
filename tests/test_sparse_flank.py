"""Survey support comparisons for sparse flanks."""

import numpy as np
import pytest

from src.empirical_isopach.core.observations import Observations


def rays(degrees, radius=1.):
    theta = np.deg2rad(degrees)
    return np.column_stack((np.sin(theta), np.cos(theta))) * np.asarray(radius).reshape(-1, 1)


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
