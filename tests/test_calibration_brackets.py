"""Cross-check independent Gaussian cluster probability and loss inequalities."""

import numpy as np
from scipy.special import ndtr

from benchmarks.wrapped_angular.calibration_brackets import SIZES, cluster_box, loss, monotone


def test_cluster_bracket_encloses_closed_form_endpoints():
    limits = np.array([0., 0., -1., 2., 0.])
    corr = np.array([.5, .5, 0., 0., .25])
    point = np.array([.1, .2, .3, .4, 1.e-18])
    lo, hi, skipped = monotone(limits, corr, point)
    assert skipped == 1 and np.all(lo[-1] == 0.) and np.all(hi[-1] == 1.)
    truth = np.zeros_like(lo)
    truth[:2] = 1./(1+np.array(SIZES))
    truth[2:4] = ndtr(limits[2:4, None])**np.array(SIZES)
    assert np.all(lo <= truth) and np.all(hi >= truth)
    assert (hi[:2] / lo[:2] <= 1.00501).all()
    for j, m in enumerate(SIZES):
        floor, ceiling = cluster_box(limits[:4], corr[:4], m, 2)
        assert (floor <= truth[:4, j]).all() and (ceiling + 1.e-14 >= truth[:4, j]).all()


def test_loss_bound_attains_opposite_rectangle_corners():
    point = np.array([.2, .3, .1, .4])
    lo = np.array([.1, .05, .97, .24])
    hi = np.array([.8, .5, .99, .77])
    selected = np.array([True, False, True, False])
    lower, upper = loss(point, selected, lo, hi)
    brute = []
    for candidate in range(16):
        mask = (candidate & (1 << np.arange(4))) > 0
        weights = point * np.where(mask, hi, lo)
        brute.append(weights[~selected].sum() / weights.sum())
    np.testing.assert_allclose([lower, upper], [min(brute), max(brute)])
