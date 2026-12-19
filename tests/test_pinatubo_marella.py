"""Checks on the Marella windows, forecast target and withholding unit."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from benchmarks import pinatubo_marella as study
from src.empirical_isopach.core.distributions import Marginals


def test_sectors_cover_geodesic_limits():
    vent = (120.345455, 15.142857)
    frame, xy = study.grid(vent)
    lon, lat = study.make_laea_transform(*vent)[1].transform(*xy.T)
    az, _, r = study.GEOD.inv(np.full(len(frame), vent[0]), np.full(len(frame), vent[1]), lon, lat)
    np.testing.assert_allclose(r/1000., frame.km, atol=2e-6, rtol=0)
    np.testing.assert_allclose(az % 360., frame.bearing, atol=2e-5, rtol=0)
    for key, fine, coarse in (("core", 95, 33), ("expanded", 225, 65), ("outer", 629, 171)):
        a = study.samples(frame, key, False)
        b = study.samples(frame, key, True)
        assert (a.sum(), b.sum()) == (fine, coarse)
        assert (b <= a).all()
        for col in ("km", "bearing"):
            assert set(frame.loc[a, col].agg(["min", "max"])) <= set(frame.loc[b, col])


class ConstantFit:
    def distribution(self, xy, observation=False, log_sd=None):
        shape = (1, len(xy))
        return Marginals([1.], np.full(shape, np.log(28.)), np.full(shape, .16 if observation else .01))


def test_survival_includes_bed_scatter(monkeypatch):
    post = ConstantFit()
    monkeypatch.setattr(study.RegionalField, "from_fit", lambda p: p)
    pred = study.predict(post, np.zeros((65, 2)), post)
    assert len(pred) == 65
    np.testing.assert_allclose(pred.archive_error_cm, 0)
    np.testing.assert_allclose(pred.bed_cm, 28.)
    np.testing.assert_allclose(pred.reach28, .5)
    np.testing.assert_allclose(pred.reach31, norm.sf(np.log(31./28.)/.4))


def test_removals_by_identity_and_reported_minima(published_artifacts):
    data, _, sites = study.evidence()
    for panel, remove in zip(study.PANELS, [set(), study.CORE, study.OUTER, set(), study.OUTER], strict=True):
        selected = study.training(data, sites.iloc[::-1], study.ABLATIONS.get(panel, panel))
        assert len(selected.xy) == 235-len(remove)
        assert set(sites.EvidenceID[~sites.row.isin(selected.row_ids)]) == remove
    scores = study.heldout(ConstantFit(), data, sites).set_index("id")
    limits = scores[scores.scale == "log survival"]
    assert limits.value_cm.round(6).to_dict() == {"P7-094": 20., "P7-095": 13., "P7-097": 13.}
    np.testing.assert_allclose(limits.log_score, norm.logsf(np.log(limits.value_cm/28.)/.4))
    exact = scores[scores.scale == "log density"]
    assert len(exact) == 5
    np.testing.assert_allclose(exact.log_score, norm.logpdf(np.log(exact.value_cm), np.log(28.), .4))


def test_decision_changes_even_below_precision_tolerance():
    grid = study.grid((120.345455, 15.142857))[0]
    trials = {}
    for power, sign in ((12, 1.), (13, -1.)):
        for panel in ("all", "drop_core", "drop_outer"):
            field = {"all": 20., "drop_core": 24.+sign*.1, "drop_outer": 16.}[panel]
            trials[panel, power] = grid.assign(bed_cm=20., field_cm=field, reach28=.05+sign*.001,
                                               reach31=np.where(grid.bearing == 205., .07, .049))
    _, checks, changes = study.summarize(trials)
    a = checks[(checks.panel == "drop_core") & (checks.window == "core")]
    for field in ("field_cm", "reach28"):
        assert (a[a.field == field].power_flips == 95).all()
        assert not a[a.field == field].passed.any()
    boundary = a[a.field == "reach31"]
    assert (boundary.regular_count == 30).all()
    assert (boundary.center_change == 0.).all()
    assert (boundary.regular_change > .02).all()
    assert boundary.grid_decision_change.all()
    assert study.response_flag(pd.Series([24., 16., 23.999]), pd.Series([20.]*3)).tolist() == [True, True, False]
    slow = changes[(changes.panel == "drop_outer") & (changes.field == "field_cm")]
    assert (slow[slow.window == "core"].count_20pct == 95).all()


def test_split_pairs_match_archived_editions(published_artifacts):
    from benchmarks import pinatubo_marella_folds as folds
    from benchmarks.pinatubo_marella_plot import figure

    blocks = folds.splits()
    assert sum(len(test.xy) for _, test, _, _ in blocks) == 529
    events = pd.read_csv(study.OUT / "events.csv")
    np.testing.assert_allclose(events.independent_log_score-events.default_log_score, events.gain,
                               rtol=0., atol=2e-8)
    summary = folds.summarize(events)
    pd.testing.assert_frame_equal(summary, pd.read_csv(study.OUT / "folds.csv"), rtol=0., atol=2e-8)
    with pytest.raises(ValueError, match="Incomplete"):
        folds.summarize(events.iloc[:-1])

    original = pd.read_csv(study.PACKET / "heldout.csv.gz")
    joined = events[events.power == 12].merge(original, on=folds.KEYS, validate="one_to_one")
    assert len(joined) == 529
    minimum = joined[joined.Kind == "lower_limit"]
    assert len(minimum) == 65
    np.testing.assert_allclose(minimum.default_log_score, np.log1p(-minimum.cdf), atol=1e-7, rtol=0.)
    assert figure(study.OUT) == (study.OUT / "comparison.svg").read_text(encoding="utf-8")
