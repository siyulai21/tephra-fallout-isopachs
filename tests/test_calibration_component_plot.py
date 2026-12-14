"""Display checks for fixed grid order and open continuous decisions."""

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_component_plot as plot


def sample():
    sites, rows = [], []
    for k in range(21):
        name = f"record-{k:02}"
        origin = plot.ORDER[k % 4]
        sites.append(dict(evidence_id=name, archived_status="high", baseline=origin,
                          half=origin, quarter=origin, intercept="open",
                          trace="compiler" if k < 18 else "named"))
        for i in range(65):
            rows.append(dict(evidence_id=name, node=i, status=plot.ORDER[(i+k) % 4],
                             lower=i/128., upper=1.))
    return sites, rows


def test_full_grid_and_boundaries():
    sites, rows = sample()
    names, status, interval = plot.arrays(sites, list(reversed(rows)))
    assert len(names) == 21
    assert status.shape == (21, 67)
    assert interval.shape == (21, 3, 2)
    np.testing.assert_array_equal(status[:, 0], 0)
    np.testing.assert_array_equal(status[:, -1], 3)
    np.testing.assert_array_equal(status[0, 1:-1], np.arange(65) % 4)
    np.testing.assert_array_equal(interval[0, :, 0], [0., 25., 50.])
    np.testing.assert_array_equal(interval[..., 1], 100.)


def test_bad_roster_or_unknown_status():
    sites, rows = sample()
    with pytest.raises(ValueError):
        plot.arrays(sites, rows[:-1]+[rows[0]])
    rows[0]["upper"] = -1.
    with pytest.raises(ValueError):
        plot.arrays(sites, rows)
    rows[0]["upper"] = 1.
    sites[0]["intercept"] = ""
    with pytest.raises(ValueError):
        plot.arrays(sites, rows)
