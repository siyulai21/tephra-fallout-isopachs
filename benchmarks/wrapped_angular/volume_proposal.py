"""Flat-amplitude proposal for the registered volume study. Point likelihoods only."""

from dataclasses import dataclass
from functools import cached_property
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import brentq
from scipy.special import log_ndtr, logsumexp, ndtr

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import SCALES, SHAPES

VAR = 16.0
D = EarthDomain.wgs84(0.0).rho_max
EARTH = 4 * np.pi * (D / 2) ** 3 / 3
THRESHOLDS = np.log([100.0, 1.0e4, 1.0e6, EARTH])
SHIFTS = {"small": -np.log(100.0), "reference": 0.0, "large": np.log(100.0)}
PROBABILITIES = (0.025, 0.5, 0.975)


def reference_centres():
    """All 24 isotropic still-air log volumes, with the exact finite disk boundary."""
    s, reach = np.array([(s, r) for s in SCALES for r in sorted({q[0] for q in SHAPES})]).T
    end = np.hypot(s, D)
    return np.log(2 * np.pi * 1e-3 * s**2 / (1 + s / reach)) + np.log1p(-s / end * np.exp(-(end - s) / reach))


def log_density(offset, variance):
    return -0.5 * (np.log(2 * np.pi * variance) + offset**2 / variance)


class Contrast:
    """Condition on observations up to a free but shared additive constant.

    Leading dimension of residuals indexes candidate means. The whitened residual
    is orthogonally projected away from a common shift before computing its norm.
    """

    def __init__(self, features, noise, residual):
        b, e = np.asarray(features), np.asarray(noise)
        r = np.atleast_2d(residual)
        n = len(b)
        if not n or e.shape != (n, n) or r.shape[1] != n or not np.isfinite(r).all():
            raise ValueError("Expected nonempty compatible finite observations")
        lower = np.linalg.cholesky(e + b @ b.T)

        def whiten(x):
            return solve_triangular(lower, x, lower=True)

        one = whiten(np.ones(n))
        h = one @ one
        self.base_var = 1 / h
        v = whiten(r.T)
        self.base_amp = one @ v / h
        self._projected = v - one[:, None] * self.base_amp
        self.log_contrast = (
            -0.5 * np.sum(self._projected**2, axis=0)
            - np.log(np.diag(lower)).sum()
            - 0.5 * ((n - 1) * np.log(2 * np.pi) + np.log(h))
        )
        self._q = whiten(b)
        self._q -= np.outer(one, one @ self._q / h)
        self.b, self.e, self.r = b, e, r

    def log_evidence(self, a0=0.0):
        return self.log_contrast + log_density(self.base_amp - a0, VAR + self.base_var)

    @property
    def coefficient_mean(self):
        return self._projected.T @ self._q

    @cached_property
    def coefficient_covariance(self):
        return np.eye(self.b.shape[1]) - self._q.T @ self._q

    @cached_property
    def amplitude(self):
        c = np.linalg.solve(self.e, np.ones(len(self.e)))
        d2 = 1.0 / c.sum()
        return c * d2, d2

    def draw(self, index, normals):
        """Conditional coefficients and conditional flat-amplitude moments for each draw."""
        chol = np.linalg.cholesky(self.coefficient_covariance)
        z = self._projected[:, index].T @ self._q + normals @ chol.T
        weights, d2 = self.amplitude
        a = (self.r[index] - z @ self.b.T) @ weights
        return z, a, d2


@dataclass
class NormalLaw:
    """A finite normal mixture with log weights, including already integrated evidence."""

    log_weights: np.ndarray
    centre: np.ndarray
    sd: np.ndarray

    def __post_init__(self):
        w, mu, sigma = np.broadcast_arrays(self.log_weights, self.centre, self.sd)
        if (
            np.any(sigma <= 0)
            or not np.isfinite(sigma).all()
            or not np.isfinite(mu).all()
            or not np.isfinite(logsumexp(w))
        ):
            raise ValueError("Invalid normal mixture")
        self.log_weights, self.centre, self.sd = w, mu, sigma

    @cached_property
    def log_norm(self):
        return logsumexp(self.log_weights)

    @cached_property
    def weights(self):
        return np.exp(self.log_weights - self.log_norm)

    def log_survival(self, x):
        return logsumexp(self.log_weights + log_ndtr((self.centre - x) / self.sd)) - self.log_norm

    def quantile(self, q):
        if not 0.0 < q < 1.0:
            raise ValueError("Expected a probability in (0,1)")
        from scipy.special import ndtri

        def root(x):
            return (self.weights * ndtr((x - self.centre) / self.sd)).sum() - q

        limits = self.centre + self.sd * ndtri(q)
        return brentq(root, limits.min() - self.sd.max(), limits.max() + self.sd.max(), xtol=1e-11)

    def log_tail_moment(self, k, x=-np.inf):
        """Numerator E[exp(k t) 1(t>x)] under this normalized mixture."""
        return (
            logsumexp(
                self.log_weights
                + k * self.centre
                + 0.5 * (k * self.sd) ** 2
                + log_ndtr((self.centre + k * self.sd**2 - x) / self.sd)
            )
            - self.log_norm
        )


def prior_law(shift=0.0):
    mu = reference_centres() + shift
    return NormalLaw(np.full_like(mu, -np.log(len(mu))), mu, np.sqrt(VAR))


def posterior(a, d2, k, *, control=None, centres=None):
    """Weight one or many proposal draws by an independent volume or amplitude law.

    Each row is an equally weighted draw, each column a prior component. For the
    original family a draw-specific amplitude centre is supplied as control.
    """
    if (control is None) == (centres is None):
        raise ValueError("Use just one prior")
    a, d2, k = (q.reshape(-1, 1) for q in np.broadcast_arrays(a, d2, k))
    if np.any(d2 <= 0):
        raise ValueError("Invalid conditional amplitude variance")
    ref = a + k
    if control is None:
        mu = np.asarray(centres).reshape(1, -1)
        offset = mu - ref
    else:
        offset = np.broadcast_to(np.ravel(control), (len(a),))[:, None] - a
    logw = log_density(offset, VAR + d2)
    mean = ref + (d2 / (VAR + d2)) * offset
    sd = np.sqrt(VAR * d2 / (VAR + d2))
    return NormalLaw(logw - np.log(logw.size), mean, sd)
