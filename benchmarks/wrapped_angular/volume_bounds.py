"""Analytic tail bounds for the independent-volume law in BOUND.md.

All probability inequalities concern exact arithmetic. Ordinary floating point
evaluates the formulae. Draws are needed only to identify the unvisited subset.
"""

from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp
from src.empirical_isopach.models.wrapped_angular.geometry import BEARING_INDEX, SHAPES
from .volume_labels import N_SHAPE, CONFIGS, LENGTH, ECCENTRICITY, MODES, normalized_mass
from .volume_proposal import D, Contrast, log_density


def radius(amplitude, power, support):
    """Bound ||B(x)||, taking the paired trigonometric identities before bounding."""
    order = np.arange(1.0, 4.0)
    return np.sqrt(
        7 * amplitude**2 / 3 * (1.0 + np.sum(order ** (-2 * power))) + support**2 * np.sum(order**-2)
    )


def geometry_integrals(s, continuation):
    """Spatial log-integral limits on all 882 transport means at once."""
    if continuation.mode not in (*MODES, "crosswind-polar"):
        raise ValueError("Transport must use the original amplitude without a planar shift")
    e = ECCENTRICITY
    alpha = 1.0 / (LENGTH * (1.0 - e))
    eta = e / (1.0 - e)
    q = np.hypot(s, D)
    core = np.log(2 * np.pi * 1.0e-3 * s**2 / (1.0 + alpha * s))
    opposite = np.tile(np.asarray(continuation.upwind_variance)[BEARING_INDEX], 3)
    branch = np.repeat([0.0, 0.5, 2.0], len(SHAPES))
    penalty = 3 * np.log1p(0.25 * opposite * eta) + 3 * np.log1p(branch * eta)
    low = core + np.log1p(-s / q * np.exp(-alpha * (q - s))) - penalty
    amplification = alpha * s * e**2 / (1.0 + np.sqrt(1.0 - e**2))
    return low, core + amplification


@dataclass
class Limits:
    """Bounds on E[t*], Var(t*) and conditional Gaussian width under the flat law."""

    lower: np.ndarray
    upper: np.ndarray
    variance: np.ndarray
    d2: np.ndarray

    def log_weight_floor(self, law):
        low, high, v, d2 = np.broadcast_arrays(self.lower, self.upper, self.variance, self.d2)
        total = np.full(low.shape, -np.inf)
        # Use a running sum to avoid a label-by-component workspace.
        for mu, sigma, lw in zip(law.centre, law.sd, law.log_weights, strict=True):
            width = sigma * sigma + d2
            distance2 = np.maximum((low - mu) ** 2, (high - mu) ** 2)
            logdensity = -0.5 * (np.log(2 * np.pi * width) + (distance2 + v) / width)
            total = np.logaddexp(total, logdensity + lw)
        return total - law.log_norm


def log_numerator_ceiling(law, d2, k, threshold):
    """For every label, use both bounds on H_k(T) before averaging over labels."""
    if np.min(d2) <= 0 or k < 0:
        raise ValueError("Positive conditional variance and nonnegative k required")
    # Integrate the tilted prior after bounding the amplitude likelihood.
    by_prior_mass = law.log_tail_moment(k, threshold) - 0.5 * np.log(2 * np.pi * d2)
    # Or take the supremum of every tilted prior term and use likelihood mass <=1.
    peak = np.maximum(threshold, law.centre + k * law.sd**2)
    by_prior_height = (
        logsumexp(law.log_weights + log_density(peak - law.centre, law.sd**2) + k * peak) - law.log_norm
    )
    return np.minimum(by_prior_mass, by_prior_height)


def envelope(design):
    """Return exact proposal log weights, geometric limits and identity residuals."""
    shape = (len(CONFIGS), N_SHAPE)
    base, low, high, var, d2 = np.empty((5, *shape))
    error_mean = error_var = 0.0
    geoms = {k: geometry_integrals(k, design.continuation) for k in design.trends}
    for g in range(len(CONFIGS)):
        (s, amp, power), b, bed, sd, e, weight = design.group(g)
        log_read = design.data.log_value - design.trends[s]
        obj = Contrast(b[:, 1:], e, log_read)
        base[g] = obj.log_contrast + design.kernel_prior + np.log(weight)
        m = obj.coefficient_mean
        averaging, v = obj.amplitude
        gvec = averaging @ b[:, 1:]
        marginal = log_read @ averaging - m @ gvec
        error_mean = max(error_mean, float(np.max(np.abs(marginal - obj.base_amp))))
        error_var = max(error_var, float(abs(v + gvec @ obj.coefficient_covariance @ gvec - obj.base_var)))
        R = radius(amp, power, design.continuation.support)
        delta = R * np.linalg.norm(m, axis=1)
        L, U = geoms[s]
        low[g] = obj.base_amp + L - delta
        high[g] = obj.base_amp + U + delta + 0.5 * R**2
        var[g] = (R + np.sqrt(obj.base_var)) ** 2
        d2[g] = v
    if (
        error_mean >= 1.0e-8
        or error_var >= 1.0e-8
        or not np.all(low <= high)
        or not np.all(d2 > 0)
        or not np.all(np.isfinite(high))
    ):
        raise ArithmeticError(f"Invalid amplitude conditioning {error_mean}, {error_var}")
    # The per-group archive weights sum to one. Remove the 4×4×4 common multiplicity.
    base -= np.log(len(CONFIGS) / len({a[3] for a in CONFIGS}))
    return base.ravel(), Limits(*[x.ravel() for x in (low, high, var, d2)]), error_mean, error_var


class TailBound:
    def __init__(self, log_mass, limits, law):
        self.log_mass = normalized_mass(log_mass)
        self.limits = limits
        self.law = law
        self.lower = self.log_mass + limits.log_weight_floor(law)
        self.upper = self.log_mass + log_numerator_ceiling(law, limits.d2, 0.0, -np.inf)
        if not np.all(self.lower <= self.upper + 1.0e-10):
            raise ArithmeticError("Evidence bounds reversed")
        self.log_lower = logsumexp(self.lower)
        self.log_upper = logsumexp(self.upper)

    def log_tail_upper(self, k, threshold=-np.inf):
        numerator = log_numerator_ceiling(self.law, self.limits.d2, k, threshold)
        x = logsumexp(self.log_mass + numerator) - self.log_lower
        return min(x, 0.0) if k == 0 else x

    def group(self, selected):
        """Extremize over the enclosing box, coupling numerator and denominator."""

        def ratio(loga, logb):
            return loga - np.logaddexp(loga, logb)

        lo = ratio(logsumexp(self.lower[selected]), logsumexp(self.upper[~selected]))
        hi = ratio(logsumexp(self.upper[selected]), logsumexp(self.lower[~selected]))
        return lo, hi
