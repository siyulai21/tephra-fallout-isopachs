"""Exercise the complete figure, including assignment ambiguity and zero probabilities."""

from matplotlib import pyplot as plt
import pandas as pd
import pytest

from benchmarks.wrapped_angular.calibration_occupancy_plot import LABELS, NAMES, TARGETS, figure, ordered


def sample():
    checks = []
    losses = []
    for i, name in enumerate(NAMES):
        bounded = int(name in LABELS)
        checks.append(dict(survey=name, status="complete", bounds=bounded, full_labels=1000*(i+1)))
        for level in TARGETS:
            value = [0., .00002, .01, .25, .51][i % 5]
            losses.append(dict(survey=name, status="complete", level=level, lower=value*.5,
                               upper=value*1.5, estimate_min=value,
                               estimate_max=value*(1.1 if bounded else 1.)))
    return dict(checks=pd.DataFrame(checks), losses=pd.DataFrame(losses))


def test_zero_limits_and_ambiguous_estimates_can_share_a_panel():
    fig = figure(sample())
    try:
        fig.canvas.draw()
        assert len(fig.axes) == 4 and len(fig.texts) == 5+2*len(NAMES)
        assert all(a.get_xlim()[0] < 0. and a.get_xlim()[1] > 1. for a in fig.axes)
        for text in fig.texts:
            box = text.get_window_extent().transformed(fig.transFigure.inverted())
            assert 0. <= box.x0 < box.x1 <= 1. and 0. <= box.y0 < box.y1 <= 1.
    finally:
        plt.close(fig)


def test_figure_rejects_crossed_losses_and_unchecked_rows():
    bad = sample()
    bad["losses"].loc[0, "lower"] = .1
    with pytest.raises(ValueError, match="Crossed"):
        ordered(bad)
    bad = sample()
    bad["checks"].loc[0, "status"] = "unresolved"
    with pytest.raises(ValueError, match="verified"):
        ordered(bad)
