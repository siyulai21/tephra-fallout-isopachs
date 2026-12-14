"""Deterministic profiles with Gaussian errors and interval reporting of diffuse fields."""

from dataclasses import dataclass
from math import exp, log, pi, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfcx, log_ndtr, logsumexp

from .calibration_design import CAP, SCATTER, THRESHOLD
from .volume_diffuse import integrate_nodes
from .volume_proposal import VAR, log_density

CUT = log(100.0)
REPORTS = {"exact": (-np.inf, np.inf), "floor": (log(THRESHOLD), np.inf), "both": (log(THRESHOLD), log(CAP))}


@dataclass(frozen=True)
class Reports:
    value: np.ndarray
    direction: np.ndarray

    @classmethod
    def from_profile(cls, readings, limits):
        a, b = limits
        y = np.asarray(readings, dtype=float)
        if y.ndim != 1 or not y.size or not np.isfinite(y).all() or not a < b:
            raise ValueError("Need a finite vector and ordered detection limits")
        # -1 is a reported upper bound, +1 a lower bound. Equalities are observed.
        return cls(np.clip(y, a, b), np.where(y < a, -1, np.where(y > b, 1, 0)))

    def counts(self):
        return {
            name: int((self.direction == i).sum()) for i, name in enumerate(("upper", "points", "lower"), -1)
        }

    def residuals(self, field):
        field = np.asarray(field)
        if field.shape != self.value.shape or not np.isfinite(field).all():
            raise ValueError("Incompatible log thicknesses")
        point = self.direction == 0
        delta = self.value - field
        return delta[point], delta[~point], self.direction[~point]


def conditioned(y, means, sigma):
    """A log weight for each component includes the entire point density and its prior mass."""
    if not len(y):
        return np.full(len(means), -log(len(means))), means, sqrt(VAR)
    mean = y.mean()
    v = sigma**2 / len(y)
    resid = log_density(y - mean, sigma**2).sum() + 0.5 * log(2 * pi * v)
    w = resid + log_density(mean - means, VAR + v) - log(len(means))
    return w, mean + (means - mean) * v / (VAR + v), sqrt(VAR * v / (VAR + v))


def inverse_mills(x):
    """Standard normal density divided by the lower probability."""
    out = np.empty_like(x, dtype=float)
    negative = x < 0
    out[negative] = sqrt(2 / pi) / erfcx(-x[negative] / sqrt(2))
    out[~negative] = np.exp(log_density(x[~negative], 1.0) - log_ndtr(x[~negative]))
    return out


class Limits:
    """Integrate the conditional amplitude density in units of its common component SD."""

    def __init__(self, log_weights, means, sd, bounds, signs, sigma):
        self.origin = means.mean()
        self.sd = sd
        self.m = (means - self.origin) / sd
        self.log_weights = log_weights
        self.location = signs * (self.origin - bounds) / sigma
        self.slope = signs * sd / sigma
        step = 2.0
        for _ in range(48):
            if self.derivative(-step) >= 0 and self.derivative(step) <= 0:
                self.mode = brentq(self.derivative, -step, step, xtol=1.0e-12)
                break
            step *= 2
        else:
            raise ArithmeticError("Could not bracket the posterior mode")

    def __call__(self, z):
        z = np.asarray(z)[..., None]
        points = logsumexp(self.log_weights + log_density(z - self.m, 1.0), axis=-1)
        return points + log_ndtr(self.location + z * self.slope).sum(axis=-1)

    def derivative(self, z):
        w = self.log_weights - 0.5 * (z - self.m) ** 2
        w = np.exp(w - w.max())
        return w @ (self.m - z) / w.sum() + self.slope @ inverse_mills(self.location + z * self.slope)

    def arm(self, start, sign, end, order):
        """Integrate away from a constrained mode, retaining the scale of a remote tail."""
        if end <= 0:
            return -np.inf
        slope = sign * self.derivative(start)
        if slope > 1.0e-7:
            raise ArithmeticError("Wrong side of the posterior mode")
        step = 1 / (1 + abs(slope))
        peak = float(self(start))
        cuts = [0.0]
        # Require a decreasing tangent with an integrable exponential tail.
        for _ in range(50):
            x = min(end, step)
            cuts.append(x)
            if x == end:
                break
            z = start + sign * x
            if self(z) < peak - 55 and sign * self.derivative(z) < -1 / step:
                break
            step *= 2
        else:
            raise ArithmeticError("Tail quadrature exhausted")
        nodes, weights = integrate_nodes(cuts, order)
        return float(logsumexp(self(start + sign * nodes) + np.log(weights)))

    def sides(self, cut, order):
        z = (cut - self.origin) / self.sd
        front = self.arm(min(z, self.mode), -1, np.inf, order)
        back = self.arm(max(z, self.mode), 1, np.inf, order)
        if z > self.mode:
            front = np.logaddexp(front, self.arm(self.mode, 1, z - self.mode, order))
        if z < self.mode:
            back = np.logaddexp(back, self.arm(self.mode, -1, self.mode - z, order))
        return np.array([front, back])


def log_parts(reports, field, log_volume, rule, index, order=24, cut=CUT, sigma=SCATTER):
    """Return log evidence below-or-equal and strictly above a fixed volume."""
    y, bounds, signs = reports.residuals(field)
    split = cut - log_volume
    if rule.anchors is None:
        value = log_density(y, sigma**2).sum() + log_ndtr(-signs * bounds / sigma).sum()
        return np.array([value, -np.inf] if split >= 0 else [-np.inf, value])
    w, m, s = conditioned(y, rule.centres - rule.anchors[index], sigma)
    if not len(bounds):
        z = (split - m) / s
        return np.array([logsumexp(w + log_ndtr(k * z)) for k in [1, -1]])
    return Limits(w, m, s, bounds, signs, sigma).sides(split, order)


def posterior(parts):
    """Keep log tails at both sides even where the displayed probability rounds to 0 or 1."""
    parts = np.asarray(parts)
    if parts.shape != (2, 2) or np.isnan(parts).any() or not np.all(np.isfinite(parts.max(axis=1))):
        raise ValueError("Expected two finite evidences")
    a, b = logsumexp(parts, axis=1)
    norm = np.logaddexp(a, b)
    below, above = logsumexp(parts, axis=0) - norm
    return dict(
        log_evidence_0=a,
        log_evidence_1=b,
        log_odds=b - a,
        probability_1=exp(b - norm),
        probability_above=exp(above),
        log_below_or_equal=below,
        log_above=above,
    )
