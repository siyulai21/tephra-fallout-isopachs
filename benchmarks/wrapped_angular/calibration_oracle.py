"""Projection and norm-ball oracles on the registered finite fallout-mass grids."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import lstsq, qr, solve_triangular, svd
from scipy.optimize import brentq
from scipy.special import gammainc, logsumexp
from scipy.stats import chi2, gamma

from .calibration_design import EARTH, FIELDS, layout, polar, true_km3, true_log_cm
from .calibration_receipts import require

SIZES = (24, 48)
ORDERS = (3, 8)
BALL_PROBABILITY = .999


@dataclass
class Grid:
    points: np.ndarray
    target: np.ndarray
    roots: np.ndarray
    angles: np.ndarray
    radii: np.ndarray
    checks: dict

    def residuals(self, means):
        """Each column is the weighted target minus a complete transported mean."""
        return (self.target[:, None]-means.T)*self.roots[:, None]


def grid(shape, seed, rings):
    """Set radial mass midpoints and check angular mass against continuous gamma densities."""
    require(rings in SIZES, "Use the registered grids")
    total = true_km3(shape)
    bearing = layout(seed)[0]
    quantiles = (np.arange(rings)+.5)/rings

    def cdf(r):
        return 1.-true_km3(shape, r)/total

    radii = np.array([brentq(lambda r: cdf(r)-q, 0., EARTH.rho_max) for q in quantiles])
    bearings = 2*rings
    angles = bearing+2.*np.pi*(np.arange(bearings)+.5)/bearings
    points = polar(np.repeat(radii, bearings), np.tile(angles, rings))
    target = true_log_cm(shape, points, bearing).reshape(rings, bearings)
    weights = np.exp(target-logsumexp(target, axis=1, keepdims=True))/rings
    # Integrate over azimuth, before applying the radial area factor r.
    # The independent derivative of true volume per unit radius is a
    # mixture of gamma densities, each normalized on the actual disk.
    expected = sum(p.volume * gamma.pdf(radii, p.shape, scale=p.scale) /
                   gammainc(p.shape, EARTH.rho_max/p.scale) for p in FIELDS[shape]) * 1.e5/radii
    observed = 2.*np.pi*np.exp(target).mean(axis=1)
    diagnostics = dict(
        radial_cdf_error=float(np.max(np.abs(cdf(radii)-quantiles))),
        angular_relative_error=float(np.max(np.abs(observed/expected-1.))),
        weight_error=float(abs(weights.sum()-1.)),
        smallest_bearing_mass=float(weights.sum(axis=0).min()),
        min_radius_km=float(radii.min()), max_radius_km=float(radii.max()),
    )
    return Grid(points, target.ravel(), np.sqrt(weights.ravel()), angles, radii, diagnostics)


@dataclass
class Rings:
    q: np.ndarray
    condition: np.ndarray

    def residual(self, weighted):
        """Project all mean shapes onto separate weighted Fourier spaces at each radius."""
        x = weighted.reshape(*self.q.shape[:2], -1)
        return x-self.q @ (self.q.swapaxes(1, 2) @ x)

    def errors(self, weighted):
        r = self.residual(weighted)
        return np.sqrt(np.einsum("ijk,ijk->k", r, r))


def fourier(angles, roots, order):
    columns = [np.ones_like(angles)]
    for j in range(1, order+1):
        columns.extend((np.cos(j*angles), np.sin(j*angles)))
    weighted = roots.reshape(-1, len(angles), 1)*np.column_stack(columns)
    lengths = np.linalg.norm(weighted, axis=1, keepdims=True)
    require(np.all(lengths > 0.), "Empty Fourier column in a positive ring")
    q, r = np.linalg.qr(weighted/lengths, mode="reduced")
    return Rings(q, np.linalg.cond(r))


@dataclass
class Ball:
    lower: np.ndarray
    upper: np.ndarray
    multipliers: np.ndarray
    coordinates: np.ndarray


def primal_dual(singular, y, orthogonal, radius):
    """Use positive multipliers, including the limiting interior and null-space cases."""
    require(radius > 0. and singular.shape == (len(y),) and (singular >= 0.).all()
            and orthogonal.shape == (y.shape[1],) and (orthogonal >= 0.).all(),
            "Invalid SVD or norm constraint")
    sy = singular[:, None]*y
    square = singular[:, None]**2
    lo = np.zeros(y.shape[1])
    hi = np.maximum(1., 2.*np.linalg.norm(sy, axis=0)/radius)
    for _ in range(70):
        middle = .5*(hi+lo)
        z = sy/(square+middle)
        inside = np.einsum("ij,ij->j", z, z) <= radius**2
        hi = np.where(inside, middle, hi)
        lo = np.where(inside, lo, middle)
    shrink = hi/(square+hi)
    primal = orthogonal+np.sum((y*shrink)**2, axis=0)
    dual = orthogonal+np.sum(y*y*shrink, axis=0)-hi*radius**2
    return Ball(np.sqrt(np.maximum(0., dual)), np.sqrt(primal), hi, sy/(square+hi))


@dataclass
class Coupled:
    qr_error: np.ndarray
    ball: Ball
    qr_beta: np.ndarray
    ball_beta: np.ndarray
    quality: dict


def norm_limit(columns):
    """Dimension before removing exact zero columns sets the registered prior ball."""
    return float(np.sqrt(chi2.ppf(BALL_PROBABILITY, columns)))


class Basis:
    """Reuse linear algebra over all means on exactly the same weighted basis."""

    def __init__(self, matrix):
        self.full = matrix
        self.active = np.any(matrix != 0., axis=0)
        self.radius = norm_limit(matrix.shape[1])
        x = matrix[:, self.active]
        require(x.shape[0] >= x.shape[1] > 0 and np.isfinite(x).all(), "Invalid complete basis")
        self.length = np.linalg.norm(x, axis=0)
        self.scaled = x/self.length
        self.q, self.r = qr(self.scaled, mode="economic")
        self.condition = float(np.linalg.cond(self.r))
        self.u, self.s, self.vt = svd(x, full_matrices=False)

    def evaluate(self, weighted):
        """Report both independent minima and the worst componentwise gap on this basis."""
        coordinates = self.q.T @ weighted
        residual = weighted-self.q @ coordinates
        free = np.linalg.norm(residual, axis=0)
        del residual
        best = int(free.argmin())
        beta = np.zeros(len(self.active))
        beta[self.active] = solve_triangular(self.r, coordinates[:, best])/self.length
        pivoted, _, rank, _ = lstsq(self.scaled, weighted[:, best], lapack_driver="gelsy")
        pivot_rms = np.linalg.norm(weighted[:, best]-self.scaled @ pivoted)
        direct_rms = np.linalg.norm(weighted[:, best]-self.full @ beta)

        y = self.u.T @ weighted
        remainder = weighted-self.u @ y
        orthogonal = np.einsum("ij,ij->j", remainder, remainder)
        del remainder
        limited = primal_dual(self.s, y, orthogonal, self.radius)
        winner = int(limited.upper.argmin())
        actual = np.zeros(len(self.active))
        actual[self.active] = self.vt.T @ limited.coordinates[:, winner]
        direct_ball = np.linalg.norm(weighted[:, winner]-self.full @ actual)
        info = dict(
            columns=len(self.active), active=int(self.active.sum()), condition=self.condition,
            qr_rank=int(rank), qr_norm=float(np.linalg.norm(beta)), qr_pivot_rms=float(pivot_rms),
            qr_direct_rms=float(direct_rms), radius=self.radius, ball_norm=float(np.linalg.norm(actual)),
            ball_direct_rms=float(direct_ball), max_ball_norm=float(np.linalg.norm(limited.coordinates, axis=0).max()),
        )
        return Coupled(free, limited, beta, actual, info)
