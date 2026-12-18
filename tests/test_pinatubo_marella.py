"""Checks on the Marella windows, forecast target and withholding unit."""

import numpy as np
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


def test_removals_by_identity_and_reported_minima():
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
