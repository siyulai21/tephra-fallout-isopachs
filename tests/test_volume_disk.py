"""Check field shapes against the implementation and independent volume controls."""

import numpy as np
import pytest

from benchmarks.wrapped_angular.volume_controls import check_api, check_disk
from benchmarks.wrapped_angular.volume_disk import Disk, Refine, LEVELS, TOL, mesh
from benchmarks.wrapped_angular.volume_proposal import D
from src.empirical_isopach.models.wrapped_angular.geometry import (
    Continuation,
    SHAPES,
    LOCAL_DIRECTION,
    TAPERED_ADVECTION,
    NORMALIZED_TRANSPORT,
    log_planar_amplification,
)


def test_production_api_and_equal_area_controls():
    assert max(check_api().values()) < 1.0e-8
    rows, err = check_disk()
    assert len(rows) == 29
    assert err < 1.0e-10
    for row in rows:
        if row["test"] == "drift":
            # Coarse aliases the narrow peak. The refinement rule must detect it.
            assert abs(row["coarse"] - row["fine"]) > TOL
        else:
            assert abs(row["coarse"]) < 1.0e-8
        assert abs(row["fine"]) < 1.0e-8
        assert abs(row["check"]) < 1.0e-8


def test_refine_extreme_keep_still_and_translate_shape():
    original = Continuation(LOCAL_DIRECTION, 19.6, (0.0,) * 16, 0.6)
    extreme = SHAPES.index((30.0, 0.98, 0.0))
    indices = np.array([extreme, 0])
    z = np.zeros((2, 125))
    key = (192.0, 1.0, 2.0)
    tested = Refine(original)(key, indices, z)
    assert tested.selected.tolist() == [True, False]
    assert not any(tested.failed)
    assert tested.final[0] == pytest.approx(252.48978622998735, abs=1.0e-10)
    alternative = Continuation(NORMALIZED_TRANSPORT, 19.6, (0.0,) * 16, 0.6)
    other = Refine(alternative)(key, indices, z)
    np.testing.assert_allclose(
        tested.final - other.final, [log_planar_amplification(192.0, 30.0, 0.98), 0.0], atol=1.0e-10
    )
    np.testing.assert_array_equal(tested.selected, other.selected)


def test_independent_batched_and_scalar_values():
    g = Disk(Continuation(TAPERED_ADVECTION, 8.0, (0.5,) * 16, 0.4), LEVELS[0])
    key = (12.0, 2.0, 1.0)
    rng = np.random.default_rng(170)
    idx = rng.integers(3 * len(SHAPES), size=20)
    z = rng.normal(size=(20, 125))
    result = g.evaluate(key, idx, z)
    for i in (0, 15, 16, 19):
        assert g.evaluate(key, idx[i : i + 1], z[i : i + 1])[0] == pytest.approx(result[i], abs=1.0e-10)
    with pytest.raises(ValueError):
        g.evaluate(key, idx, z[:1])
    with pytest.raises(ValueError):
        mesh(D + 1.0, 8, 128, 0.0)
