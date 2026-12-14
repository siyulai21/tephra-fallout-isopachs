"""Fabricated footprints with repeated values, supplied before prospective score access."""

from itertools import product
import sys

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular import calibration_trial_overlap as figure


def artificial():
    rows = []
    for flag, (mode, shape, seed, arm) in enumerate(product(
            figure.MODES, figure.FAMILIES, figure.SEEDS, figure.ARMS)):
        y = .3*np.cos(flag/4.)
        row = dict(shape=shape, mode=mode, seed=seed, arm=arm, passed=int(flag % 11 != 0),
                   truth_km3=24., map_km3=24.*np.exp(y), abs_log_error=abs(y))
        for level in figure.LEVELS_CM:
            row[f"iou_{level:g}"] = .5+.39*np.sin(flag+level)
            row[f"iou_{level:g}_spread"] = .15
        rows.append(row)
    return pd.DataFrame(rows)


def test_both_grids_and_all_sites_visible():
    table = artificial()
    data = figure.scatter_data(table)
    assert len(data) == 12 and all(a.shape == (21, 4, 4) for a in data.values())
    assert sum(np.count_nonzero(a[:, :, 3] == 0) for a in data.values()) == 23*4
    for a in data.values():
        assert np.all(a[:, :, 1] == .075)
        assert np.all(a[:, :, 2] == a[:, :1, 2])
    fig = figure.plot(data, manufactured=True)
    fig.canvas.draw()
    assert len(fig.axes) == 12
    for panel in fig.axes:
        marks = sum(len(c.get_offsets()) for c in panel.collections if c.__class__.__name__ == "PathCollection")
        assert marks == 84
    figure.plt.close(fig)


def test_invalid_areas_and_mixed_surveys():
    for col, bad in (("iou_0.5", 1.1), ("iou_32_spread", -.1), ("abs_log_error", .0)):
        table = artificial()
        table.loc[0, col] = bad
        with pytest.raises(ValueError):
            figure.scatter_data(table)
    with pytest.raises(ValueError):
        figure.scatter_data(artificial().iloc[1:])


def test_rejected_release_never_writes_a_chart(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["chart", "--release", str(tmp_path), "--output", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        figure.main()
    assert error.value.code == 2 and not (tmp_path/"overlap.png").exists()
