"""Scale and coordinate checks for the published Taal comparison."""
import numpy as np
import pytest

from benchmarks.taal_geometry import areas, calibrate, compare, directions


def test_bar_and_ticks_represent_ground_length_separately():
    test = np.array([[100., 700.], [100., 544.], [256., 544.], [256., 700.]])
    bar, ticks = areas(test)
    assert bar == pytest.approx(900.)
    assert 900 < ticks < 960
    np.testing.assert_allclose(areas(test[::-1]), [bar, ticks])
    with pytest.raises(ValueError, match="residual"):
        calibrate([10., 30., 70.], [0., 10., 20.])


def test_scale_checks_distinguish_map_and_plot():
    levels = np.array([45., 10., 1.5, .5, .3, .1, .05])
    printed = np.array([22.90, 123.24, 436.77, 764.24, 1107.91, 2285.22, 3864.89])
    outlines, graph = compare(levels, printed)
    assert (outlines.max_error_summed < .03).all()
    assert (outlines.stress_min > 1.7*printed[::-1][:3]).all()
    assert max(abs(graph.printed_residual_px)) < 1.2
    assert max(abs(graph.summed_residual_px)) > 170


def test_directional_axes_and_radius_convention():
    rows = directions()
    assert len(rows) == 8
    assert min(rows.half_km/rows.text_km) > 1.7
    assert max(abs(rows.divided_km/rows.text_km-1)) < .021
    assert max(rows.max_residual_px) < 2.
    assert min(rows.samples) == 8
