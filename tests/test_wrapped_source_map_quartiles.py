"""Keep the fitted median when sampled quartiles cross at a source cell."""
from types import SimpleNamespace

import numpy as np

from src.empirical_isopach.visualization.thickness_band import PROBABILITIES, field_quantiles


def test_conditioned_quartiles_preserve_median_at_source_crossing():
    raw = np.array([[2.7, 1.3], [3.1, 1.4], [3.0, 1.5]])
    deposit = SimpleNamespace(params=object(), prior_only=False, local=lambda xy: xy[:, 0] < 5)

    def values(xy, probabilities):
        assert probabilities == PROBABILITIES
        return raw.copy()

    view = SimpleNamespace(deposit=deposit, values=values)
    band = field_quantiles(view, np.array([[3., 4.], [90., 35.]]))
    assert np.all(np.diff(band, axis=0) >= 0)
    np.testing.assert_array_equal(band[1], raw[1])
    np.testing.assert_array_equal(band[:, 1], raw[:, 1])
