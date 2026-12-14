"""Controls for the common-geometry replay and its independent completed-vector update."""
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_marginal_repeat as repeat
from benchmarks.wrapped_angular import calibration_marginal_stored as stored
from benchmarks.wrapped_angular.calibration_continuation import summary
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular.geometry import (
    Continuation, CROSSWIND_POLAR,
)


def sample():
    data = Observations([[0., 0.], [0., 0.], [3., 6.], [7., 2.], [1., 3.]],
                        [.4, .8, -.1, -.5, 1.], [False, False, False, True, True],
                        [.1, .3, .2, .15, .4], np.arange(5),
                        lower_censored=[False, False, False, False, True],
                        interval_log_upper=[np.nan, np.nan, np.nan, np.nan, 1.5],
                        reported_minimum=[True, False, False, False, False])
    axis = 1.001
    law = Continuation.from_training(CROSSWIND_POLAR, data.xy, axis)
    field = SimpleNamespace(axis=axis, continuation=law)
    return data, field, summary(axis, law)


@pytest.mark.parametrize("name", ["axis", "support", "inner_radius_km", "mode"])
def test_geometry_requires_exact_identity_even_at_one_ulp(name):
    data, field, expected = sample()
    expected[name] = "other" if name == "mode" else np.nextafter(expected[name], np.inf)
    with pytest.raises(ValueError, match="Mismatched stored geometry"):
        next(stored.model(data, data.xy, field, expected))


def test_retained_training_and_probe_matrix_and_direct_conditioning():
    data, field, expected = sample()
    block = next(stored.model(data, data.xy, field, expected))
    np.testing.assert_array_equal(block.matrix, block.probe)
    np.testing.assert_array_equal(block.means, block.target)
    law, panel, score = stored.joint(data, block)
    assert score.shape == (stored.SHAPE_COUNT,)
    assert panel.a.shape == (stored.SHAPE_COUNT, 2)
    mean_error, var_error = stored.direct(data, block, law)
    assert mean_error < 1.e-10 and var_error < 1.e-10
    law.mean[0, 0] -= .01
    with pytest.raises(ValueError, match="completed-reading"):
        stored.direct(data, block, law)


def test_earlier_record_identities_and_all_six_repeats():
    frame, _, saved = repeat.references()
    assert len(frame) == len(saved) == 29
    assert tuple(frame.loc[frame.basis != 0., "survey"]) == repeat.NAMES
    assert frame.loc[frame.basis != 0., "bounded"].min() >= 1
    repeat.signature()
