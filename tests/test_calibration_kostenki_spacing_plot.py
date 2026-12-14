"""Chart checks for the upper bracket and externally rounded endpoint labels."""

from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from benchmarks.wrapped_angular import calibration_kostenki_spacing_plot as plot

OUT = Path(__file__).resolve().parents[1]/"comparisons"/"wrapped-angular-covariance"/"calibration"/"kostenki"/"spacing"


def test_brackets_and_cutoff():
    rows = plot.read(OUT)
    fig = plot.chart(rows)
    fig.canvas.draw()
    ax, = fig.axes
    assert ax.get_xlim()[0] < .025 < ax.get_xlim()[1]
    assert len(ax.texts) == 12
    assert [x.get_text() for x in ax.get_yticklabels()] == [
        "Same position", "Within 10 m", "Within 100 m", "Within 1 km"]
    for row, label in zip(rows, ax.texts, strict=True):
        x = float(row["maximum_survival"])
        assert label.get_text() == f"{ceil(x*1.e5)/1.e5:.3%}"
        assert label.get_position()[0] > x
    plt.close(fig)
    with pytest.raises(ValueError, match="threshold"):
        plot.chart(rows[::-1])
