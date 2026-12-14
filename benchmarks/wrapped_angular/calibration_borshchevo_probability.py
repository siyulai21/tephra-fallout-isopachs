"""Scalar Gaussian mixture calculations and one-location uncertainty bounds in log cm."""

from math import erfc, fsum, sqrt
import numpy as np
from scipy.special import ndtr, ndtri

from .calibration_receipts import require

LEVELS = (.025, .5, .975)
READINGS = (1., 5., 12., 15., 20., 25.)
RANGES = (("below_1", 0., 1., False), ("usual", 5., 20., True), ("up_to_25", 0., 25., True))
CDF_ERROR = 1.e-9
LOG_ERROR = 1.e-7
ORDER = ("low", "covered", "high")


def outcomes(left, right, *, open_left=False, open_right=False):
    """Status possibilities for a continuous CDF range. Equality with a percentile is covered."""
    require(-CDF_ERROR <= left <= right <= 1.+CDF_ERROR, "Invalid CDF range")
    require(left < right or not (open_left or open_right), "Empty CDF range")
    low, _, high = LEVELS
    reaches = right > low or (right == low and not open_right)
    within = left < high or (left == high and not open_left)
    return tuple(k for k, flag in zip(ORDER, (left < low, reaches and within, right > high)) if flag)


def sensitive(left, right, *, open_left=False, open_right=False):
    """Widen before intersecting the probability range, retaining open source endpoints."""
    return outcomes(max(0., left-CDF_ERROR), min(1., right+CDF_ERROR),
                    open_left=open_left, open_right=open_right)


def archive_upper(probability, thickness=12., minimum=.045, target=.975):
    """Inverse CDF limit from one known bed probability and a Gaussian variance floor."""
    p = probability-CDF_ERROR
    require(0. < target <= p < 1. and thickness > 0. and minimum > 0., "Invalid archive probability or floor")
    return thickness*np.exp(-sqrt(minimum)*(ndtri(p)-ndtri(target)))


class Curves:
    """CDFs sharing components, with SD either fixed or chosen by side of the mean."""

    def __init__(self, weights, mean, left, right=None):
        w = np.asarray(weights, dtype=float)
        self.mean = np.asarray(mean, dtype=float)
        self.left = np.asarray(left, dtype=float)
        self.right = self.left if right is None else np.asarray(right, dtype=float)
        require(self.mean.shape == self.left.shape == self.right.shape
                and self.mean.ndim == 2 and w.shape == (len(self.mean),), "Wrong marginal dimensions")
        require(np.isfinite(w).all() and np.all(w > 0.) and abs(fsum(w)-1.) <= 1.e-10,
                "Invalid marginal probabilities")
        require(np.isfinite(self.mean).all() and np.isfinite(self.left).all()
                and np.isfinite(self.right).all() and min(self.left.min(), self.right.min()) > 0.,
                "Invalid marginal means or scales")
        self.raw_weights, self.weights = w, w / fsum(w)

    def cdf(self, t):
        deviation = t-self.mean
        sd = self.left if self.left is self.right else np.where(deviation <= 0., self.left, self.right)
        return self.weights @ ndtr(deviation/sd)

    def scalar(self, t):
        """Separate Python erfc summation for the numerical root guard."""
        answers = []
        for x, m, left, right in zip(t, self.mean.T, self.left.T, self.right.T, strict=True):
            values = ((v-x)/((a if x <= v else b)*sqrt(2.))
                      for v, a, b in zip(m, left, right, strict=True))
            answers.append(.5*fsum(w*erfc(z) for w, z in zip(self.weights, values, strict=True)))
        return np.array(answers)

    def inverse(self, p):
        """Return log quantiles and their diagnostics. A numerical plateau fails the guard."""
        require(0. < p < 1., "Invalid quantile level")
        roots = self.mean + ndtri(p)*(self.left if p <= .5 else self.right)
        lo, hi = roots.min(axis=0), roots.max(axis=0)
        require(np.all(self.cdf(lo) <= p+CDF_ERROR) and np.all(self.cdf(hi) >= p-CDF_ERROR),
                "Component quantiles do not bracket the mixture quantile")
        for _ in range(68):
            mid = .5*(lo+hi)
            below = self.cdf(mid) < p
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        x = .5*(lo+hi)
        error = np.abs(self.cdf(x)-p)
        minus, plus = p-self.scalar(x-LOG_ERROR), self.scalar(x+LOG_ERROR)-p
        require(np.max(error) < CDF_ERROR and np.all(minus > 0.) and np.all(plus > 0.),
                f"Lost numerical quantile bracket at {p}")
        return x, error, minus, plus


def envelope(curves, mean_limit, sd_first, sd_second, floor):
    """All candidate locations must obey the limits relative to column zero."""
    delta, first, second, minimum = (
        np.asarray(x, dtype=float) for x in (mean_limit, sd_first, sd_second, floor)
    )
    require(all(x.shape == curves.weights.shape and np.isfinite(x).all() and np.all(x >= 0.)
                for x in (delta, first, second, minimum)), "Invalid continuity bounds")
    require(curves.left is curves.right, "Expected Gaussian site marginals")
    m, sd = curves.mean, curves.left
    mean_shift = np.abs(m-m[:, :1]).max(axis=1)
    sd_shift = np.abs(sd-sd[:, :1]).max(axis=1)
    require(np.all(mean_shift <= delta) and np.all(sd_shift <= first) and np.all(sd_shift <= second),
            "Location change exceeded a continuity bound")
    require(np.all(minimum > 0.) and np.all(sd.min(axis=1) >= minimum), "SD below its lower bound")
    change = np.minimum(first, second)
    low = np.maximum(minimum, sd[:, 0]-change)
    high = sd[:, 0]+change
    lower = Curves(curves.raw_weights, m[:, :1]+delta[:, None], low[:, None], high[:, None])
    upper = Curves(curves.raw_weights, m[:, :1]-delta[:, None], high[:, None], low[:, None])
    return lower, upper
