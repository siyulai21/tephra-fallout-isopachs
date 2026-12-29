"""Separate gaps from the final threshold crossing along a sampling ray."""

import numpy as np

from benchmarks import andes_chaiten_influence as influence


def test_first_coverage_gap_and_last_sample_are_separate():
    p = np.zeros(len(influence.KM))
    p[[1, 2, -1]] = .1
    result = list(influence.reach(p, {"control": 0}))
    assert result[0]["n_at_or_above"] == 3
    assert result[0]["gaps"] == 1 and result[0]["outer_ge"]
    assert result[0]["first_km"] == .5 and result[0]["last_km"] == 150
    assert result[1]["last_km"] == -1 and not result[1]["outer_ge"]
