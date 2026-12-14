"""Lower bounds on volume exceedance under the continuous archived Gaussian mixture.

Jensen in geographic space, followed by an exact Gaussian tail for the
average log thickness, avoids replacing a continuous deposit by point masses.
Subdivide radius to enclose averages. No Earth-grid draw is used.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import cos, log, pi, radians
import numpy as np
from scipy.special import ndtr

from src.empirical_isopach.models.wrapped_angular.geometry import (
    BANDS, CROSSWIND_POLAR, LOCAL_DIRECTION, NORMALIZED_TRANSPORT, TAPERED_ADVECTION,
    SHAPES, heat_weights,
)

# The four polar continuations share this antipodal taper in geometry.py.
DIAMETER = 2 * 6371.007180918
CANDIDATES = [(r0, r1, angle)
              for r0, r1 in [(50., 200.), (100., 500.), (250., 800.),
                             (400., 1000.), (600., 1200.), (700., 1450.)]
              for angle in (2., 5., 9., 15.)]
SHAPE = np.array(SHAPES)
# Isotropic attenuation and eccentricity-zero modes still have an orientation
# for their residuals. Choose the same zero bearing as the model.
ANGLES = np.unique(SHAPE[:, 2])
ANGLE_INDEX = np.searchsorted(ANGLES, SHAPE[:, 2])


@dataclass(frozen=True)
class Sector:
    start: float
    end: float
    half_degrees: float

    def __post_init__(self):
        if not (0 < self.start < self.end < DIAMETER and 0 < self.half_degrees < 90):
            raise ValueError("Use a finite, outward-facing sector inside the physical disk")

    @property
    def half(self):
        return radians(self.half_degrees)

    @property
    def area(self):
        return self.half * (self.end**2 - self.start**2)


@lru_cache(maxsize=64)
def radial_factors(start, end, scale, cells):
    """Positive factors bounded by endpoint products, regardless of net monotonicity."""
    if cells < 1:
        raise ValueError("Require at least one radial cell")
    edges = np.linspace(start, end, cells + 1)
    w = np.diff(edges**2) / (end**2 - start**2)
    q = np.hypot(edges, scale)
    rim = np.sqrt(1. - (edges / DIAMETER)**2)
    h = edges / q
    h0, h1 = h[:-1] * rim[1:], h[1:] * rim[:-1]
    return w, edges, q, h0, h1, rim


@lru_cache(maxsize=128)
def radial_basis(start, end, design, support, cells):
    """Enclose the radial coefficients of each angular harmonic averaged in area."""
    scale, amplitude, power = design
    w, r, q, h0, h1, rim = radial_factors(start, end, scale, cells)
    squared = r[:, None]**2
    steps = (amplitude / np.sqrt(3.)) * squared / (squared + BANDS**2)
    spectrum = heat_weights(float(power))

    def reference(h):
        return 1. + sum(h**(2*j) / j**(2*power) for j in (1, 2, 3))

    def variance(h):
        return sum(a*a*h**(2*j) for j, a in enumerate(spectrum))

    normal0 = np.sqrt(reference(h0) / variance(h1))
    normal1 = np.sqrt(reference(h1) / variance(h0))
    bounds = []
    for j, a in enumerate(spectrum):
        low = (w * normal0 * a * h0**j) @ steps[:-1]
        high = (w * normal1 * a * h1**j) @ steps[1:]
        bounds.append((j, low, high))
    if support:
        ref = r / np.hypot(r, BANDS[0])
        g0, g1 = ref[:-1] * rim[1:], ref[1:] * rim[:-1]
        for j in (1, 2, 3):
            length = BANDS[2] if j == 1 else BANDS[1]
            envelope = (length / np.hypot(r, length))**j * (support/j)
            # scale >= BANDS[0], hence local^j - h^j is nonnegative.
            low = w @ (np.maximum(0., g0**j - h1**j) * envelope[1:])
            high = w @ (np.maximum(0., g1**j - h0**j) * envelope[:-1])
            bounds.append((j, np.atleast_1d(low), np.atleast_1d(high)))
    return bounds


def mean_basis(region, design, support, cells):
    """A box enclosing the true mean basis row at each transport bearing."""
    if (not np.isfinite(design).all() or design[0] < BANDS[0] or design[1] <= 0
            or design[2] not in (1., 2.) or not 0. <= support <= 1.):
        raise ValueError("Unsupported regional design")
    centre = [np.full((len(ANGLES), 1), 4.)]
    radius = [np.zeros_like(centre[0])]
    for order, lo, hi in radial_basis(region.start, region.end, tuple(design), support, cells):
        factors = (np.ones_like(ANGLES),) if order == 0 else (np.cos(order*ANGLES), np.sin(order*ANGLES))
        for trig in factors:
            # sinc here means sin(x)/x, integrated symmetrically about the bearing.
            direction = (trig * np.sinc(order * region.half / pi))[:, None]
            centre.append(direction * ((hi + lo) / 2.))
            radius.append(np.abs(direction) * ((hi - lo) / 2.))
    return np.column_stack(centre), np.column_stack(radius) + 1.e-12


@lru_cache(maxsize=256)
def mean_transport_floor(region, scale, cells, mode=CROSSWIND_POLAR):
    """A lower bound on the area average of each polar log-transport mean."""
    w, r, q, h0, _, rim = radial_factors(region.start, region.end, scale, cells)
    reach, e, _ = SHAPE.T
    alpha = 1. / (reach * (1. - e))
    ratio = e / (1. - e)
    # Sector average of cos(theta - bearing). The exponential is linear
    # in the projected coordinate on the log-thickness scale.
    avg_cos = np.sinc(region.half / pi)
    along = r[:-1] * rim[1:] * avg_cos
    if mode == TAPERED_ADVECTION:
        along *= 1. - scale / q[:-1]
    base = (log(100.) - np.log1p(alpha * scale)
            + np.log1p(alpha[:, None] * q[:-1]) @ w
            - 3. * (w @ np.log(q[1:] / scale))
            - alpha * (w @ (q[1:] - scale) - e * (w @ along)))
    if mode == NORMALIZED_TRANSPORT:
        base -= alpha * scale * (1. - np.sqrt(1. - e**2))
    core = scale / q[:-1]
    fraction = 1. - scale / q[1:]
    deflection = 1. - h0 * avg_cos
    worst = 1. - h0 * cos(region.half)
    # Opposing variance <= 1. Concavity bounds each mean log dilution by
    # log(1 + mean stretch), retaining the three dilution labels separately.
    base -= 3. * np.log1p(ratio * (w @ (core*fraction*(worst/2.)**3)))
    finite = base - 3. * np.log1p(ratio * (w @ (core*fraction*deflection)))
    long_range = base - 3. * np.log1p(ratio * (w @ (fraction*deflection)))
    return np.concatenate((base, finite, long_range)) - 1.e-10


def tail_floor(excess, low_sd, high_sd):
    """The least one-sided Gaussian probability compatible with the moment bounds."""
    # At equality a degenerate Gaussian puts no mass strictly above
    # the threshold, even if the deviation could also be positive.
    sd = np.where(excess <= 0., low_sd, high_sd)
    result = np.where(excess > 0., 1., 0.)
    live = sd > 0.
    result[live] = ndtr(excess[live] / sd[live])
    return result


def validate(regional):
    """Reject a malformed partition or covariance before computing a probability."""
    weights = np.asarray(regional.weights)
    if (weights.ndim != 1 or not weights.size or not np.isfinite(weights).all()
            or np.any(weights < 0.) or not np.isclose(weights.sum(), 1., rtol=0., atol=1.e-10)):
        raise ValueError("Require normalized nonnegative posterior weights")
    if not np.isfinite(regional.axis) or regional.axis <= 0:
        raise ValueError("Invalid projection scale")
    seen = np.zeros(weights.size, dtype=int)
    for group in regional.groups:
        ids, labels = group.index, group.shape
        if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
                or (ids < 0).any() or (ids >= weights.size).any()):
            raise ValueError("Invalid component indices")
        if (labels.shape != ids.shape or not np.issubdtype(labels.dtype, np.integer)
                or (labels < 0).any() or (labels >= 3 * len(SHAPE)).any()):
            raise ValueError("Invalid transport label")
        np.add.at(seen, ids, 1)
        c = group.covariance
        if (c.ndim != 2 or not c.size or c.shape[0] != c.shape[1]
                or not np.isfinite(c).all() or not np.array_equal(c, c.T)
                or np.linalg.eigvalsh(c).min() < 0.):
            raise ValueError("Require a symmetric positive semidefinite covariance")
        if group.beta.shape != (len(ids), len(c)) or not np.isfinite(group.beta).all():
            raise ValueError("Invalid coefficient means")
    if np.any(seen != 1):
        raise ValueError("Each mixture component must occur once")
    return weights / weights.sum()


def sector_bounds(regional, region, levels, cells):
    """One bound per component. Never add probabilities for overlapping sectors."""
    validate(regional)
    return _one_sector(regional, region, levels, cells)


def _one_sector(regional, region, levels, cells):
    continuation = regional.continuation
    allowed = (LOCAL_DIRECTION, CROSSWIND_POLAR, NORMALIZED_TRANSPORT, TAPERED_ADVECTION)
    if (regional.covariance != "wrapped" or continuation.mode not in allowed
            or region.start < continuation.inner_radius_km):
        raise ValueError("Use archived polar transport outside the inner continuation")
    if (np.ndim(levels) != 1 or not len(levels) or not np.isfinite(levels).all()
            or np.any(np.asarray(levels) <= 0)):
        raise ValueError("Use positive finite volume thresholds")
    results = np.full((len(regional.weights), len(levels)), np.nan)
    fixed = log(region.area * 1.e-5) - np.log(levels)
    cache = {}
    for group in regional.groups:
        if group.design not in cache:
            centre, error = mean_basis(region, group.design, continuation.support, cells)
            floor = mean_transport_floor(region, group.design[0], cells, continuation.mode)
            cache[group.design] = centre, error, floor
        centre, error, floor = cache[group.design]
        # Norm induced by the PSD covariance. Bound its largest eigenvalue
        # by the maximum absolute row sum, valid for a symmetric covariance.
        c = group.covariance
        op_bound = np.sqrt(np.max(np.abs(c).sum(axis=1)))
        sd = np.sqrt(np.maximum(0., np.sum((centre @ c) * centre, axis=1)))
        uncertainty = np.linalg.norm(error, axis=1) * op_bound + 1.e-10
        direction = ANGLE_INDEX[group.shape % len(SHAPE)]
        means = (np.sum(centre[direction] * group.beta, axis=1)
                 - np.sum(error[direction] * np.abs(group.beta), axis=1))
        margin = (floor[group.shape] + means)[:, None] + fixed
        low = np.maximum(0., sd - uncertainty)[direction, None]
        high = (sd + uncertainty)[direction, None]
        results[group.index] = tail_floor(margin, low, high)
    if not np.isfinite(results).all():
        raise ValueError("Incomplete or nonfinite component bounds")
    return results


def best_bounds(regional, levels, cells=256, candidates=CANDIDATES):
    """Maximize individual valid bounds and mix with the retained posterior weights."""
    weights = validate(regional)
    best = np.zeros((len(weights), len(levels)))
    winner = np.full(best.shape, -1, dtype=int)
    eligible = False
    for i, args in enumerate(candidates):
        region = Sector(*args)
        if region.start < regional.continuation.inner_radius_km:
            continue
        eligible = True
        value = _one_sector(regional, region, levels, cells)
        winner[value > best] = i
        best = np.maximum(best, value)
    if not eligible:
        raise ValueError("No sector lies wholly outside the inner continuation")
    return weights @ best, best, winner
