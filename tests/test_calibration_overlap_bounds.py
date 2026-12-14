"""Check the overlap brackets against independent one- and two-dimensional calculations."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import norm

from benchmarks.wrapped_angular.calibration_overlap_bounds import analytic, distance


@pytest.mark.parametrize("first,second,low,high", [
    (1., 1., -.4, 1.),
    (1., -.2, -.1, 1.5),
    (4., 2., -.5, 1.5),
    (-3., -2.5, -.4, np.inf),
    (.5, .9, -np.inf, np.inf),
    (-12., -13., 0., 1.),
])
def test_one_site_likelihood_ratio_cutoff(first, second, low, high):
    threshold = np.clip(.5*(first+second), low, high)
    exact = abs(ndtr(threshold-first)-ndtr(threshold-second))
    args = np.array([first]), np.array([second]), 1., low, high
    limits = distance(*args, .002)
    direct = analytic(*args)
    assert limits["tv_low"] <= exact <= limits["tv_high"]
    assert 1.-direct["affinity"]-1.e-12 <= exact <= direct["analytic_ceiling"]+1.e-12
    assert direct["max_affinity_error"] < 1.e-12


def test_uncensored_product_order_and_symmetry():
    original = np.array([-1., -.4, .8, 1.5, .3])
    other = np.array([-.5, -.4, .7, .4, 1.1])
    exact = 2.*ndtr(np.linalg.norm(original-other)/1.2)-1.
    for x, y in ((original, other), (other, original), (original[::-1], other[::-1])):
        limits = distance(x, y, .6, -np.inf, np.inf, .002)
        assert limits["tv_low"] <= exact <= limits["tv_high"]
        assert limits["tv_high"]-limits["tv_low"] < 1.e-4
        assert limits["max_negative"] < 1.e-11


def test_two_site_mixed_reporting_against_direct_integral():
    p, q = np.array([-.8, .4]), np.array([.7, -.1])
    sd, low, high = .6, -.4, .8

    def overlap(x, y):
        # Conditional on the first reading or flag the remaining density
        # ratio has one crossover and at most two discrete atoms.
        cross = .5*(p[1]+q[1])+sd*sd*np.log(x/y)/(q[1]-p[1])
        edges = np.array([-np.inf, low, np.clip(cross, low, high), high, np.inf])
        a = np.diff(ndtr((edges-p[1])/sd))
        b = np.diff(ndtr((edges-q[1])/sd))
        return np.minimum(x*a, y*b).sum()

    atom1 = overlap(ndtr((low-p[0])/sd), ndtr((low-q[0])/sd))
    atom2 = overlap(ndtr((p[0]-high)/sd), ndtr((q[0]-high)/sd))
    both = quad(lambda x: overlap(norm.pdf(x, p[0], sd), norm.pdf(x, q[0], sd)), low, high,
                epsabs=1.e-12, epsrel=1.e-12)[0]
    exact = 1.-atom1-atom2-both
    limits = distance(p, q, sd, low, high, .001)
    assert limits["tv_low"] <= exact <= limits["tv_high"]
    assert limits["tv_high"]-limits["tv_low"] < 1.e-5
