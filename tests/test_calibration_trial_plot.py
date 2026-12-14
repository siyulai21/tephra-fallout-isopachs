"""Display boundaries and invented forecasts only. No study archives are opened."""

from itertools import product
import sys

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular import calibration_trial_plot as plot


def fabricated():
    """A fake 252-fit roster, with invented totals and missing converged subsets."""
    trials = []
    for i, j, k, m in product(range(4), range(3), range(7), range(3)):
        value = i+3*j+7*k+m
        point = np.exp(.5*np.sin(value)-.37*m)
        low = .66*point
        high = (1.5 if i != 2 else 1.e3)*point
        passed = int(not (k == 5 and m == 1 or value % 11 == 0))
        row = dict(shape=list(plot.FAMILIES)[i], seed=plot.SEEDS[j], arm=plot.ARMS[k], mode=plot.MODES[m],
                   truth_km3=1., map_km3=point, draw_q025=low, draw_q50=1.15*point, draw_q975=high,
                   passed=passed, covered=int(low <= 1. <= high), survey_sha256=f"{i}-{j}-{k}")
        row.update(abs_log_error=abs(np.log(point)), log_error=np.log(point), interval_score=2.*point,
                   log_width=np.log(high/low), tail_error=point-1., iou_1=.02*(value % 50),
                   coverage95=.5, draw_abs_log_error=0., iou_8=.5, iou_32=.5)
        row["iou_0.5"] = .5
        trials.append(row)
    frame = pd.DataFrame(trials)
    pairs = pd.DataFrame(plot.calibration_summary.pair_scores(frame))
    summaries = pd.DataFrame(plot.calibration_summary.summaries(pairs, paired=True))
    return frame, summaries


def test_volume_ratios_keep_all_warning_rows():
    frame, _ = fabricated()
    groups = plot.ratio_data(frame.sample(frac=1., random_state=42))
    assert all(v.shape == (3, 21, 6) for v in groups.values())
    assert sum(v[:, :, 4].sum() for v in groups.values()) == frame.passed.sum()
    assert sum(v[:, :, 5].sum() for v in groups.values()) == frame.covered.sum()
    np.testing.assert_allclose(groups["single"][0, 0, :4], np.log10([1., .66, 1.15, 1.5]))
    for v in groups.values():
        lo, hi, positions, labels = plot.ticks(v)
        assert lo < v[..., :4].min() and hi > v[..., :4].max()
        assert len(positions) == len(labels) and labels[list(positions).index(0.)] == "1"
    with pytest.raises(ValueError, match="Incomplete"):
        plot.ratio_data(frame.iloc[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        plot.ratio_data(pd.concat([frame.iloc[1:], frame.iloc[1:2]]))
    with pytest.raises(ValueError, match="Invalid"):
        plot.ratio_data(frame.assign(covered=1-frame.covered))


def test_display_retains_empty_comparisons():
    _, contrasts = fabricated()
    groups = plot.contrasts(contrasts)
    assert len(groups) == 5 and sum(len(items) for _, items in groups) == 32
    name, count, values = groups[0][1][5]
    assert name == "Sector" and count == 0 and np.isnan(values[:, 1]).all()
    assert plot.formatted(values[0, 1]) == "—"
    assert plot.formatted(-.012345) == "−0.0123"
    assert plot.formatted(2.e-13) == "≈0"
    with pytest.raises(ValueError, match="Incomplete"):
        plot.contrasts(contrasts.iloc[:-1])
    with pytest.raises(ValueError, match="Invalid"):
        plot.contrasts(contrasts.assign(blocks=0))


def test_draw_two_complete_invented_figures():
    frame, contrasts = fabricated()
    first = plot.intervals(plot.ratio_data(frame), manufactured=True)
    second = plot.paired(plot.contrasts(contrasts), manufactured=True)
    assert len(first.axes) == 12 and len(second.axes) == 1
    assert all(f.texts[0].get_text().startswith("Manufactured") for f in (first, second))
    plot.plt.close(first)
    plot.plt.close(second)


def test_incomplete_or_unreviewed_release_never_generates_a_figure(tmp_path, monkeypatch, capsys):
    output = tmp_path/"charts"
    monkeypatch.setattr(sys, "argv", ["check", "--release", str(tmp_path), "--output", str(output)])

    def failure(*args, **kwargs):
        raise ArithmeticError("HIDDEN")

    monkeypatch.setattr(plot.calibration_summary, "tables", failure)
    with pytest.raises(SystemExit):
        plot.main()
    assert not output.exists() and "HIDDEN" not in capsys.readouterr().err
    monkeypatch.setattr(plot.calibration_summary, "tables", lambda _: {})
    monkeypatch.setattr(plot.calibration_crosscheck, "report", failure)
    with pytest.raises(SystemExit):
        plot.main()
    assert not output.exists() and "HIDDEN" not in capsys.readouterr().err
