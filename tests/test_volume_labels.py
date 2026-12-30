"""Coverage of the complete-label proposal and random streams."""

import numpy as np
import pytest
from scipy.special import logsumexp

from benchmarks.wrapped_angular.volume_labels import (
    N_LABEL,
    N_SHAPE,
    CONFIGS,
    inversion,
    attributes,
    Geometry,
    normalized_mass,
    shift,
)
from benchmarks.wrapped_angular.volume_trial import geometry, ROSTER, sample, SIZE
from benchmarks.wrapped_angular.volume_proposal import Contrast


def test_complete_grid_and_pinned_cases(di_vito_replay):
    assert N_SHAPE == 882 and N_LABEL == 225792
    attrs = attributes(np.arange(N_LABEL))
    assert attrs["extreme"].sum() == 16 * 3 * 64
    assert len(CONFIGS) == 256
    for i, j in ROSTER:
        model = geometry(i, j)
        assert len(model.data.xy) == (42, 123, 76)[i]
        assert len(model.kernel_prior) == N_SHAPE
        assert not np.any(model.data.censored)
        assert sum(x[3][2] for x in CONFIGS) == pytest.approx(64.0)
    with pytest.raises(ValueError):
        Geometry(model.data, model.latitude, "original")


def test_plateau_probability_and_inversion():
    logw = np.array([0.0, -np.inf, -1.0e6, -1.0, -400.0])
    cdf, stats = inversion(logw)
    assert stats["positive"] == 4
    assert stats["lost_count"] == 2
    assert stats["lost_log_probability"] == pytest.approx(logsumexp(normalized_mass(logw)[[2, 4]]))
    assert cdf[-1] == 1.0
    first = sample(cdf, 2, 0, 0, 0)
    other = sample(cdf, 2, 0, 0, 1)
    again = sample(cdf, 2, 0, 0, 0)
    assert len(first[0]) == SIZE
    assert set(first[0]) == {0, 3}
    assert not np.array_equal(first[0], other[0])
    assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    with pytest.raises(ValueError):
        inversion(np.array([-np.inf]))


def test_selected_groups_use_exact_basis_and_noise(di_vito_replay):
    model = geometry(0, 0)
    labels = np.array([0, N_LABEL - 1, N_SHAPE - 1, 5 * 882 + 7, 1, 17 * 882 + 329, 0])
    # Enco lacks near-source directional support. Production retains precisely
    # the 119 nonconstant regional coefficients, with no extra local dipoles.
    assert model.continuation.support == 0.0
    normals = np.random.default_rng(155).normal(size=(len(labels), 119))
    got = model.simulate(labels, normals)
    for row, idx in enumerate(labels):
        g, j = divmod(idx, N_SHAPE)
        key, b, bed, sd, e, w = model.group(g)
        c = Contrast(b[:, 1:], e, model.data.log_value - model.trends[key[0]][j])
        z, a, d2 = c.draw(np.array([0]), normals[row : row + 1])
        np.testing.assert_allclose(got["z"][row], z[0], atol=1.0e-10)
        assert got["a"][row] == pytest.approx(a[0], abs=1.0e-11)
        assert got["d2"][row] == pytest.approx(d2)
        assert got["offset"][row] == pytest.approx(shift(key[0])[j])
        np.testing.assert_allclose(e, bed + np.diag(sd**2 + model.data.log_sd**2 + 1.0e-9))
