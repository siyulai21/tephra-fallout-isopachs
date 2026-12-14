"""Display checks on manufactured local probability discrepancies."""

import pandas as pd
import pytest

from benchmarks.wrapped_angular import calibration_marginal_plot as chart


def toy():
    rows = []
    for flags in (False, True):
        n = 22 if flags else 7
        for kind, q in (("fixed", 4), ("quantile", 3)):
            for j, role in enumerate(chart.ROLES):
                middle = (j+1)*(.002 if flags else 1.e-7)
                half = .004 if flags else 0.
                rows.append(dict(bounded=flags, surveys=n, comparisons=n*q, role=role, kind=kind,
                                 mean=middle, mean_lower=max(0., middle-half), mean_upper=middle+half,
                                 maximum=3*middle, maximum_lower=3*middle-half, maximum_upper=3*middle+half))
    return pd.DataFrame(rows)


def test_percentage_points_and_uncertainty_remain_separate():
    frame = toy()
    rows = chart.inventory(frame)
    assert len(rows) == 40
    assert tuple(rows[True, "fixed", chart.ROLES[0], "mean"]) == (0., .2, .6)
    assert rows[False, "fixed", chart.ROLES[0], "mean"][0] == pytest.approx(1.e-5)
    figure = chart.draw(rows)
    assert len(figure.axes) == 4
    chart.plt.close(figure)


def test_missing_or_inconsistent_marginal_role_fails():
    frame = toy()
    with pytest.raises(ValueError, match="Missing"):
        chart.inventory(frame.iloc[:-1])
    frame.loc[0, "maximum_upper"] = .9
    rows = chart.inventory(frame)
    assert rows[False, "fixed", chart.ROLES[0], "maximum"][2] == 90.
    frame.loc[0, "maximum_upper"] = 0.
    with pytest.raises(ValueError, match="crossed"):
        chart.inventory(frame)
    frame.loc[0, "maximum_upper"] = 1.+1.e-15
    with pytest.raises(ValueError, match="crossed"):
        chart.inventory(frame)
