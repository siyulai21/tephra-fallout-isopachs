"""Controls for probe provenance, direct probability bounds and paired summaries."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr, ndtri

from benchmarks.wrapped_angular import calibration_marginal_compare as summary
from benchmarks.wrapped_angular.calibration_marginal_ratio import PAIRS, summarize
from benchmarks.wrapped_angular.calibration_marginal_report import controls
from benchmarks.wrapped_angular.calibration_marginal_sites import FIXED, QUANTILES, ROLES, SHAPE, locations


def fixture():
    data = SimpleNamespace(xy=np.array([[1., 1.], [2., 4.], [1., 10.]]), row_ids=np.array([2, 5, 3]),
                           censored=np.zeros(3, bool), reported_minimum=np.array([False, True, False]))
    xy, sites = locations(data, 30.)
    cuts = np.tile(np.r_[np.log(FIXED), ndtri(QUANTILES)], (SHAPE[0], 1))
    cdf = ndtr(cuts)
    record = dict(reference=dict(sites=3, bounds=0, minima=1, measured=2), latitude=30., sites=sites,
                  packet=dict(packet_cdf_error=np.max(np.abs(cdf[:, 4:]-QUANTILES))),
                  details=dict(omitted=.01, retained=3, smallest_variance=.02))
    arrays = dict(station_xy=data.xy, row_ids=data.row_ids, censored=data.censored,
                  reported_minimum=data.reported_minimum, cuts=cuts, packet=cdf, xy=xy)
    return record, arrays


def test_geometry_and_point_restriction_are_checked_before_interpretation():
    record, arrays = fixture()
    packet = arrays["packet"]
    arrays["point_cdf"] = np.stack([packet*.992, packet])
    prior = pd.DataFrame([dict(slug="site", retained_mass=.99, retained_components=3)]).set_index("slug")
    (full, lo, hi), result = controls("site", record, arrays, prior)
    np.testing.assert_array_equal(full, hi)
    np.testing.assert_array_equal(full, lo)
    assert result["cdf_over_support"] < 0.
    arrays["point_cdf"][0] *= .9
    with pytest.raises(ValueError, match="discrepancy"):
        controls("site", record, arrays, prior)
    arrays["station_xy"][0, 0] = 2.
    with pytest.raises(ValueError, match="registered probes"):
        controls("site", record, arrays, prior)


def test_sufficient_moments_and_direct_one_event_refinement_flags():
    _, arrays = fixture()
    known = arrays["packet"]
    record = dict(details=dict(ratio_error=0., event_error=0., max_log_ratio=0., smallest_variance=.02,
                               underflows=0, quadrature_omitted=1.e-11))
    paired = summarize(np.ones((2, PAIRS)), np.broadcast_to(known, (2, PAIRS, *SHAPE)))
    paired["cuts"] = arrays["cuts"]
    paired["quadrature"] = np.stack([known, known])
    (estimate, lo, hi), diagnostic = summary.bounded("askja-1875", record, paired)
    np.testing.assert_allclose(estimate, known)
    assert ((lo <= known) & (known <= hi)).all() and diagnostic["outside"] == 0.
    paired["quadrature"][0] *= .9
    with pytest.raises(ValueError, match="refinement"):
        summary.bounded("askja-1875", record, paired)
    paired["quadrature"] = np.concatenate([paired["quadrature"], [known*.999, known]])
    _, diagnostic = summary.bounded("askja-1875", record, paired)
    assert diagnostic["final_change"] > 1.e-7 and diagnostic["initial_change"] > 1.e-7


def test_interval_and_gap_contrasts_obey_opposite_corner_limits():
    _, arrays = fixture()
    ref = arrays["packet"]
    probabilities = (ref.copy(), ref.copy(), ref.copy())
    # A discrepancy at both gap roles, ordered CDFs with fixed uncertainty.
    for p, shift in zip(probabilities, (.02, .01, .03), strict=True):
        p[-2:] = np.minimum(1., p[-2:]+shift)
    all_cases = []
    for case in range(29):
        base = dict(survey=f"case-{case}", bounded=case < 22)
        rows, bands = summary.comparisons(base, arrays, probabilities)
        assert len(rows) == 35 and len(bands) == 5
        assert bands[0]["lower"] == pytest.approx(.95)
        assert bands[-1]["lower"] == pytest.approx(.985-.055)
        assert bands[-1]["upper"] == pytest.approx(1.-.035)
        all_cases.extend(rows)
    data = pd.DataFrame(all_cases)
    means, gaps = summary.summaries(data)
    assert len(gaps) == 8 and (gaps["lower"] > 0.).all()
    assert (gaps["upper"] > gaps.difference).all() and (gaps.sign == "above").all()
    selected = means[(means.role == ROLES[-1]) & (means.kind == "quantile")]
    np.testing.assert_allclose(selected["mean"], .02)
    np.testing.assert_allclose(selected["mean_lower"], .01)
    with pytest.raises(ValueError, match="repeated"):
        summary.summaries(pd.concat([data, data.iloc[:1]]))
