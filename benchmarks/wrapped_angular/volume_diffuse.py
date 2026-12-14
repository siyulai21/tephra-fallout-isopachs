"""Repeated observations of two diffuse fields. Only the design geometry is random here."""

from dataclasses import dataclass
from functools import lru_cache
from math import sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr, logsumexp, ndtr, roots_legendre

from .calibration_design import SCATTER
from .volume_proposal import SHIFTS, VAR, reference_centres

CENTRES = reference_centres()
LIMIT = 14.0


@dataclass(frozen=True)
class Rule:
    model: str
    shift: str
    anchors: tuple[float, float] | None

    @property
    def centres(self):
        return CENTRES + SHIFTS[self.shift]

    def reverse(self):
        return Rule(self.model, self.shift, None if self.anchors is None else self.anchors[::-1])


def rules(log_volumes):
    """Change shape 1 alone when switching from shared amplitude to independent volume."""
    v0, v1 = map(float, log_volumes)
    yield Rule("oracle", "none", None)
    for shift in SHIFTS:
        yield Rule("shared", shift, (v0, v0))
        yield Rule("independent", shift, (v0, v1))
    yield Rule("midpoint", "reference", ((v0 + v1) / 2,) * 2)


@lru_cache(maxsize=12)
def gauss(order):
    return roots_legendre(order)


def integrate_nodes(cuts, order):
    left, right = np.asarray(cuts[:-1]), np.asarray(cuts[1:])
    z, w = gauss(order)
    scale = (right - left)[:, None] / 2
    return (left[:, None] + scale * (z + 1)).ravel(), (w * scale).ravel()


def change(first, second):
    """Probability of a switch from 0 to 1 for a common residual normal.

    Arguments are the two standardized log odds means. Reflect right tails before
    subtracting. A backward switch is obtained by reversing the arguments.
    """
    before, after = np.broadcast_arrays(first, second)
    flip = before + after > 0
    large = log_ndtr(np.where(flip, -before, after))
    small = log_ndtr(np.where(flip, -after, before))
    return np.exp(large) * (-np.expm1(np.minimum(0.0, small - large)))


def probability(log_odds, sd):
    if sd:
        return ndtr(log_odds / sd)
    return 0.5 * (1 + np.sign(log_odds))


def oracle(d, truth, sigma=SCATTER):
    scale = np.linalg.norm(d) / sigma
    return dict(
        expected_log_odds=(truth - 0.5) * scale**2,
        choose_1=ndtr((truth - 0.5) * scale),
        error=ndtr(-scale / 2),
    )


class Survey:
    """Sufficient statistics of the independent sample mean and residual contrast."""

    def __init__(self, d, truth, offset=0.0, sigma=SCATTER):
        d = np.asarray(d, dtype=float)
        if (
            d.ndim != 1
            or not d.size
            or not np.all(np.isfinite(d))
            or truth not in (0, 1)
            or not np.isfinite([offset, sigma]).all()
            or sigma <= 0
        ):
            raise ValueError("Invalid difference or generating law")
        self.truth = truth
        # Exact zero contrast for an exactly constant vector.
        self.bar = d[0] + np.mean(d - d[0])
        self.sd = np.linalg.norm(d - self.bar) / sigma
        self.mean = (truth - 0.5) * self.sd**2
        self.origin = truth * self.bar + offset
        self.se = sigma / sqrt(d.size)

    def log_ratio(self, z, rule):
        a, b = rule.anchors
        t = self.origin + self.se * np.asarray(z)

        # Both log densities are equal-weight mixtures. Normalization cancels.
        def h(x):
            return logsumexp(-0.5 * (x[..., None] - rule.centres) ** 2 / (VAR + self.se**2), axis=-1)

        return h(t + a + ((b - a) - self.bar)) - h(t + a)

    def score(self, z, rule):
        return self.mean + self.log_ratio(z, rule)

    def grid(self, order, *ratios):
        # log h is strictly concave by the mixture curvature result and
        # Gaussian convolution. Each shifted log density ratio crosses at most once.
        cuts = set(np.linspace(-LIMIT, LIMIT, 8))
        for f in ratios:
            left, right = f(np.array([-LIMIT, LIMIT]))
            if np.sign(left) * np.sign(right) < 0:
                cuts.add(brentq(f, -LIMIT, LIMIT, xtol=2e-13))
        z, w = integrate_nodes(sorted(cuts), order)
        weights = w * np.exp(-z * z / 2) / sqrt(2 * np.pi)
        if abs(weights.sum() - 1) > 5.0e-13:
            raise ArithmeticError("Normal weight check failed")
        return z, weights

    def evaluate(self, rule, order):
        score = lambda z: self.score(z, rule)
        z, w = self.grid(order, *(() if self.sd else (score,)))
        value = score(z)
        return dict(
            expected_log_odds=w @ value,
            choose_1=w @ probability(value, self.sd),
            error=w @ probability((1 - 2 * self.truth) * value, self.sd),
        )

    def paired(self, first, second, order):
        """Switches on the same readings. The two rules share their denominator."""
        if first.shift != second.shift or first.anchors[0] != second.anchors[0]:
            raise ValueError("Paired rules need the same first-shape prior")
        a = lambda z: self.score(z, first)
        b = lambda z: self.score(z, second)
        # Subtract the log density ratios before adding a possibly large common residual.
        delta = lambda z: self.log_ratio(z, second) - self.log_ratio(z, first)
        z, w = self.grid(order, *((delta,) if self.sd else (a, b, delta)))
        if self.sd:
            x, y = a(z) / self.sd, b(z) / self.sd
            return w @ change(x, y), w @ change(y, x)
        diff = probability(b(z), 0.0) - probability(a(z), 0.0)
        return w @ np.maximum(0.0, diff), w @ np.maximum(0.0, -diff)
