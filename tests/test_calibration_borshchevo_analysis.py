"""End-to-end postprocessing controls on a known Normal law and synthetic movement bounds."""

from math import exp, log
import numpy as np
import pytest
from scipy.special import ndtr, ndtri

from benchmarks.wrapped_angular import calibration_borshchevo_analysis as analysis
from benchmarks.wrapped_angular import calibration_borshchevo_archive as archive
from benchmarks.wrapped_angular import calibration_borshchevo_probability as prob


def test_known_moving_distribution():
    ids = ("nominal", "southeast")
    mean, sd = np.array([[0., .1]]), np.array([[.7, .66]])
    law = prob.Curves([1.], mean, sd)
    limits = dict(mean_limit=[.12], sd_first=[.1], sd_second=[.2], floor=[.5])
    model = np.array([ndtr((np.log(t)-mean[0])/sd[0]) for t in prob.READINGS])
    known = dict(bed_median_cm=1., cdf=ndtr(log(12.)/.7))
    values = analysis.analyse("bed", ids, law, limits, model, known)
    assert len(values["cuts"]) == 18 and len(values["intervals"]) == 9
    assert len(values["quantiles"]) == 9 and len(values["checks"]) == 1
    upper = next(r for r in values["quantiles"] if r["site"] == analysis.DISK and r["probability"] == .975)
    assert upper["upper_cm"] == pytest.approx(exp(.12+.8*ndtri(.975)))
    assert upper["lower_cm"] == pytest.approx(exp(-.12+.6*ndtri(.975)))
    assert upper["sensitive_ratio_lower"] < upper["ratio_to_upper"]
    assert values["checks"][0]["archive_upper_cm"] >= exp(.7*ndtri(.975))
    for r in values["cuts"]:
        if r["thickness_cm"] == 12.:
            assert r["status"] == "high"
    for r in values["intervals"]:
        if r["scenario"] == "below_1":
            assert r["compatible"] == "low|covered"
    model[0, 1] += .01
    with pytest.raises(ValueError, match="CDF disagreement"):
        analysis.analyse("bed", ids, law, limits, model, known)


def test_variation_limits_and_probability_ties():
    cases = dict(mean_limit=np.ones(2), sd_first=np.array([.2, .2]), sd_second=np.array([.3, .1]),
                 floor=np.array([.25, .25]))
    law = prob.Curves([.5, .5], [[.1, .1], [.1, 0.]], [[.9, .9], [.9, .75]])
    with pytest.raises(ValueError, match="continuity"):
        prob.envelope(law, **cases)
    assert analysis.statuses({}, .975, .975)["status"] == "unresolved"
    assert analysis.statuses({}, .975, .975)["raw"] == "covered"
    assert set(analysis.statuses({}, .02, .98)["compatible"].split("|")) == set(prob.ORDER)


def test_protocol_matches_crosswalk():
    receipt = archive.protocol()
    assert receipt["plan"] == archive.PLAN and receipt["envelope"] == archive.ENVELOPE
    assert len(receipt["inputs"]) == 5
