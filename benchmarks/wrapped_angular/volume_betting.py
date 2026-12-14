"""Invert bounded-weight tests for simultaneous finite-sampling confidence sets.

For a trial probability or quantile use the sign of each conditional CDF
residual. The expectation of the product of each set of bets at the true
target is one. This uses independence of draws, not of prior components.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr, logsumexp, ndtr

from .volume_proposal import VAR, SHIFTS, reference_centres

RATES = 2.0 ** (-np.arange(1, 15))
BUDGET = 27 * 7
LIMIT = np.log(2 * BUDGET / 0.05)
NORMALIZER = 1 / np.sqrt(2 * np.pi * VAR)
EDGE = 1.0e-12
X_TOL = 1.0e-7
P_TOL = 1.0e-8


def log_product(a, w, q):
    """One-sided test, with 'a' either the weighted CDF or its weighted complement."""
    if not (0.0 < q < 1.0):
        raise ValueError("Need an interior probability")
    r = a / q - w
    return float(logsumexp([np.log1p(rate * r).sum() for rate in RATES]) - np.log(len(RATES)))


@dataclass
class Bracket:
    interval: tuple
    margins: tuple
    inner: tuple


def invert(peak, lower, upper, low_test, high_test, tolerance, *, bounded):
    """The first test decreases with the candidate, the second increases.

    The pooled solution must be in both acceptance sets. Preserve the last
    rejection as the outward endpoint. An extreme unresolved tail returns
    the respective full probability edge or infinite log-volume bound.
    """
    if not (np.isfinite([peak, lower, upper, tolerance]).all() and lower <= peak <= upper and tolerance > 0):
        raise ValueError("Invalid starting bracket")
    intervals = []
    inner = []
    margins = []

    def checked(test, x):
        value = test(x)
        if not np.isfinite(value):
            raise ArithmeticError("Nonfinite test at proposed boundary")
        return value

    for edge, test, finite, infinite in ((lower, low_test, 0.0, -np.inf), (upper, high_test, 1.0, np.inf)):
        accept = peak
        if checked(test, accept) > 1.0e-6:
            raise ArithmeticError("Pooled solution outside the acceptance set")
        if checked(test, edge) < LIMIT:
            intervals.append(finite if bounded else infinite)
            inner.append(edge)
            margins.append(None)
            continue
        rejected = edge
        while abs(accept - rejected) > tolerance:
            x = accept + 0.5 * (rejected - accept)
            if x in (accept, rejected) or not np.isfinite(x):
                raise ArithmeticError("Test inversion stalled at floating-point resolution")
            if checked(test, x) < LIMIT:
                accept = x
            else:
                rejected = x
        inside = checked(test, accept) - LIMIT
        outside = checked(test, rejected) - LIMIT
        if not (inside < 0 <= outside):
            raise ArithmeticError("Invalid test inversion")
        intervals.append(rejected)
        inner.append(accept)
        margins.append((inside, outside))
    return Bracket(tuple(intervals), tuple(margins), tuple(inner))


def tail_set(upper_mass, lower_mass, w):
    p = min(1.0 - EDGE, max(EDGE, float(upper_mass.sum() / w.sum())))
    return invert(
        p,
        EDGE,
        1.0 - EDGE,
        lambda v: log_product(upper_mass, w, v),
        lambda v: log_product(lower_mass, w, 1.0 - v),
        P_TOL,
        bounded=True,
    )


@dataclass
class WeightedCDF:
    """Second implementation for fixed draws. Complete the square in log volume."""

    masses: np.ndarray
    centre: np.ndarray
    inv_sd: np.ndarray

    def __post_init__(self):
        self.masses = np.asarray(self.masses, dtype=float)
        if self.masses.ndim != 2 or not self.masses.size:
            raise ValueError("Expect one row per draw and one column per mass")
        # Only parameters may broadcast. Repeating masses would change both
        # normalization and the number of independent factors in the tests.
        self.centre = np.broadcast_to(self.centre, self.masses.shape)
        self.inv_sd = np.broadcast_to(self.inv_sd, self.masses.shape)
        self._log_masses = None
        self.w = self.masses.sum(axis=1)
        if not (
            np.all(np.isfinite(self.centre))
            and np.all(np.isfinite(self.inv_sd))
            and np.all(self.inv_sd > 0.0)
            and np.all(self.masses >= 0.0)
            and np.max(self.w) <= 1.0 + 1.0e-14
            and self.w.sum() >= np.finfo(float).tiny
        ):
            raise ValueError("Invalid conditional weights")
        self.sum_w = self.w.sum()

    @classmethod
    def from_draws(cls, draws, name, key="final"):
        fields = [key, "a", "d2"] + (["offset"] if name == "planar" else [])
        cols = [np.asarray(draws[field], dtype=float) for field in fields]
        if not all(c.ndim == 1 and c.shape == cols[0].shape and np.all(np.isfinite(c)) for c in cols):
            raise ValueError("Draw columns must be aligned finite vectors")
        k, a, v = (c[:, None] for c in cols[:3])
        if np.any(v <= 0):
            raise ValueError("Conditional variance must be positive")
        t = k + a
        if name in SHIFTS:
            loc = reference_centres()[None, :] + SHIFTS[name]
        elif name in ("original", "planar", "tapered"):
            loc = k - cols[3][:, None] if name == "planar" else k
        else:
            raise ValueError("Unknown prior")
        inv_sd = np.sqrt(1.0 / v + 1.0 / VAR)
        mean = (t / v + loc / VAR) / inv_sd**2
        exponent = -0.5 * (loc - t) ** 2 / (VAR + v)
        ratio = np.sqrt(VAR / (VAR + v)) * np.exp(exponent)
        obj = cls(ratio / ratio.shape[1], mean, inv_sd)
        # A negligible mixture weight can dominate the upper tail. Form its
        # logarithm directly, retaining the original linear factors for tests.
        obj._log_masses = 0.5 * (np.log(VAR) - np.log(VAR + v)) + exponent - np.log(ratio.shape[1])
        if not np.isfinite(obj._log_masses).all():
            raise ArithmeticError("Nonfinite analytic mass")
        return obj

    def mass(self, x, upper=False):
        z = ((self.centre - x) if upper else (x - self.centre)) * self.inv_sd
        return (self.masses * ndtr(z)).sum(axis=1)

    def log_survival(self, x):
        logw = self._log_masses
        if logw is None:
            with np.errstate(divide="ignore"):
                logw = np.log(self.masses)
        return logsumexp(logw + log_ndtr((self.centre - x) * self.inv_sd)) - logsumexp(logw)

    def quantile(self, q):
        left = np.min(self.centre - 12.0 / self.inv_sd)
        right = np.max(self.centre + 12.0 / self.inv_sd)
        return brentq(lambda x: self.mass(x).sum() / self.sum_w - q, left, right, xtol=1.0e-12)

    def quantile_set(self, q):
        # At a low candidate the complement is excessive, and conversely.
        peak = self.quantile(q)
        return invert(
            peak,
            np.min(self.centre - 50.0 / self.inv_sd),
            np.max(self.centre + 50.0 / self.inv_sd),
            lambda x: log_product(self.mass(x, True), self.w, 1.0 - q),
            lambda x: log_product(self.mass(x), self.w, q),
            X_TOL,
            bounded=False,
        )

    def survival_set(self, x):
        return tail_set(self.mass(x, True), self.mass(x), self.w)
