"""Machine-scale agreement, no rounding or snapping of independent predictions."""
import numpy as np
import pytest

from benchmarks.pacific_dilution_alignment import alignment


def test_nearest_and_equal_stations():
    axis = 1.001
    xy = np.array([[4., 3.], [4., -3.], [5., 5.]])
    original = xy.copy()
    exact = np.linalg.norm(xy*[1./axis, axis], axis=1)[0]
    for stored in (exact, np.nextafter(exact, np.inf), np.nextafter(exact, 0.)):
        result = alignment(xy, axis, stored)
        assert result["closest"] == [0, 1]
        assert result["projected_km"] == exact
        assert result["effective_km"] == min(stored, exact)
        assert np.array_equal(xy, original)
    with pytest.raises(ValueError, match="discrepancy"):
        alignment(xy, axis, exact-1.1e-8)


def test_zero_stays_zero():
    xy = np.array([[2., 0.], [0., 0.]])
    assert alignment(xy, 1., 9.e-14)["effective_km"] == 0.
    assert alignment(xy[[1]]+1.e-14, 1., 0.)["effective_km"] == 0.
