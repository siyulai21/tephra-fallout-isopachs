"""Protect the Borshchevo figure against accidental pooling or flipped enclosure limits."""

from math import exp, sin

import pytest

from benchmarks.wrapped_angular import calibration_borshchevo_plot as plot


def mock_table():
    rows = []
    for field, _, _ in plot.FIELDS:
        for p, scale in zip(plot.PROBABILITIES, (.00007, .012, .78), strict=True):
            for i, site in enumerate(plot.SITES):
                y = scale*exp(.02*sin(i))
                rows.append(dict(field=field, probability=p, site=site, lower_cm=y, upper_cm=y))
            rows.append(dict(field=field, probability=p, site=plot.DISK, lower_cm=.8*scale, upper_cm=1.2*scale))
    return rows


def test_separate_laws_and_all_locations():
    rows = mock_table()
    assert len(plot.values(rows)) == 204
    with pytest.raises(ValueError, match="Incomplete"):
        plot.values(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        plot.values(rows+[rows[0]])
    rows[0]["lower_cm"] = rows[0]["upper_cm"] = 1.e-10
    with pytest.raises(ValueError, match="outside"):
        plot.values(rows)


def test_visualization_axes():
    fig = plot.draw(mock_table())
    try:
        assert len(fig.axes) == 3 and fig.axes[0].get_xscale() == "log"
        for axis in fig.axes[1:]:
            assert len(axis.collections) == 2
            assert all(len(c.get_offsets()) == 16 for c in axis.collections)
    finally:
        plot.plt.close(fig)
