"""Check numeric comparisons and chart reading order on the public release."""

from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from benchmarks.wrapped_angular import calibration_kostenki_plot as plot

PATH = Path(__file__).resolve().parents[1]/"comparisons"/"wrapped-angular-covariance"/"calibration"/"kostenki"


def test_threshold_roster_and_figure():
    rows = plot.read(PATH)
    fig = plot.chart(rows)
    fig.canvas.draw()
    left, right = fig.axes
    assert left.get_xlim()[1] > .025
    assert len(right.texts) == 5
    assert [text.get_text() for text in left.get_yticklabels()] == ["1.35 cm", "1.40 cm", "1.45 cm"]
    assert len(right.get_yticklabels()) == 4
    assert all(t.get_text().endswith("%") for t in right.texts[:4])
    plt.close(fig)
    with pytest.raises(ValueError, match="threshold"):
        plot.chart(rows[::-1])
    rows[0]["maximum_survival"] = "0."
    with pytest.raises(ValueError, match="envelope"):
        plot.chart(rows)
