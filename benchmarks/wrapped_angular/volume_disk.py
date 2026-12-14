"""Whole-field quadrature for the independent-volume pilot.

Use one production basis evaluation on the north ray to get all radial
amplitudes. Sines and cosines of the same order have the same radial factors.
The only repeated disk evaluations left are small matrix products and the
selected angular trends. No effective cutoff or pointwise median is used.
"""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.special import roots_legendre

from src.empirical_isopach.models.wrapped_angular.geometry import (
    BEARING_INDEX,
    BANDS,
    LOCAL_DIRECTION,
    NORMALIZED_TRANSPORT,
    REFERENCE_ORDERS,
    SHAPES,
    TAPERED_ADVECTION,
    basis,
    log_planar_amplification,
)
from .volume_proposal import D

LEVELS = ((8, 128, 0.0), (12, 256, 0.5), (20, 512, 0.25))
TOL = 0.0001
KERNEL_D = 2 * 6371.007180918  # geometry.py uses a rounded authalic radius


def mesh(inner, order, count, phase):
    if not 0 <= inner <= D or count <= 0 or order <= 0:
        raise ValueError("Invalid disk grid")
    cuts = np.unique(np.r_[0.0, inner, 2.0 ** np.arange(14), D])
    lo, hi = np.arcsin(cuts[:-1] / D), np.arcsin(cuts[1:] / D)
    x, w = roots_legendre(order)
    t = (0.5 * (hi + lo)[:, None] + 0.5 * (hi - lo)[:, None] * x).ravel()
    dr = (0.5 * (hi - lo)[:, None] * w).ravel() * D * np.cos(t)
    r = D * np.sin(t)
    return r, 2 * np.pi * (np.arange(count) + phase) / count, np.log(r * dr * (2 * np.pi / count) * 1.0e-5)


def harmonics(theta):
    a = np.asarray(theta)
    return np.stack([np.ones_like(a)] + [fn(m * a) for m in range(1, 9) for fn in (np.cos, np.sin)])


def radial_terms(r, scale, amplitude, power, continuation):
    xy = np.column_stack((np.zeros_like(r), r))
    b = basis(xy, 1.0, scale, amplitude, power, "wrapped", continuation)
    if not np.all(b[:, 0] == 4.0) or b.shape[1] != 1 + 17 * len(BANDS) + 6 * bool(continuation.support):
        raise ValueError("Unexpected production basis")
    main = b[:, 1 : 1 + 17 * len(BANDS)].reshape(len(r), 17, len(BANDS)).copy()
    main[:, 2::2] = main[:, 1::2]
    extra = b[:, 1 + 17 * len(BANDS) :].copy()
    extra[:, 1::2] = extra[:, ::2]
    return main, extra


def coefficients(terms, z):
    main, extra = terms
    width = main.shape[1] * main.shape[2]
    z = np.atleast_2d(z)
    if z.shape[1] != width + extra.shape[1]:
        raise ValueError("Expected one coefficient per nonconstant column")
    result = np.einsum("rlj,nlj->nrl", main, z[:, :width].reshape(len(z), 17, -1))
    if extra.size:
        result[:, :, 1 : 1 + 2 * len(REFERENCE_ORDERS)] += extra[None, :, :] * z[:, None, width:]
    return result


def shape_mean(r, theta, scale, index, continuation):
    """One shape, in radius by bearing order. Bearings run clockwise from north."""
    branch, j = divmod(int(index), len(SHAPES))
    if branch not in (0, 1, 2) or continuation.mode not in (
        LOCAL_DIRECTION,
        NORMALIZED_TRANSPORT,
        TAPERED_ADVECTION,
        "crosswind-polar",
    ):
        raise ValueError("Expected a local or polar transport label")
    length, e, angle = SHAPES[j]
    alpha = 1.0 / (length * (1.0 - e))
    r = np.asarray(r)[:, None]
    q = np.hypot(scale, r)
    core = scale / q
    along = r * np.sqrt(np.maximum(0.0, 1.0 - (r / KERNEL_D) ** 2)) * np.cos(theta - angle)
    advect = 1.0 - core if continuation.mode == TAPERED_ADVECTION else 1.0
    m = np.log(100.0) + np.log1p(alpha * q) - np.log1p(alpha * scale) - 3 * np.log(q / scale)
    m = m - alpha * ((q - scale) - e * along * advect)
    if continuation.mode == NORMALIZED_TRANSPORT:
        m -= log_planar_amplification(scale, length, e)
    if e:
        spread = continuation.upwind_variance[BEARING_INDEX[j]] * e / (1.0 - e) * core * (1.0 - core)
        deflection = 1.0 - along / q
        m -= 3 * np.log1p(spread * (deflection * 0.5) ** 3)
        if branch:
            stretch = e / (1.0 - e) * (1.0 - core) * deflection
            m -= 3 * np.log1p(stretch * core if branch == 1 else stretch)
    return m


def integrate(log_cm, log_area):
    """Stable log sum for batches of (radius,bearing) fields."""
    log_mass = log_cm + log_area[:, None]
    top = log_mass.max(axis=(-1, -2), keepdims=True)
    log_mass -= top
    np.exp(log_mass, out=log_mass)
    return top[..., 0, 0] + np.log(log_mass.sum(axis=(-1, -2)))


class Disk:
    def __init__(self, continuation, level):
        self.continuation = continuation
        self.r, self.theta, self.log_area = mesh(continuation.inner_radius_km, *level)
        self.angular = harmonics(self.theta)
        # Bound memory independently of the number of visited label groups.
        self.radial = lru_cache(maxsize=16)(self._radial)
        self.trend = lru_cache(maxsize=24)(self._trend)

    def _radial(self, scale, amplitude, power):
        return radial_terms(self.r, scale, amplitude, power, self.continuation)

    def _trend(self, scale, index):
        return shape_mean(self.r, self.theta, scale, index, self.continuation)

    def evaluate(self, key, indices, z):
        """Same basis, one selected mean and coefficient vector per draw."""
        if len(indices) != len(z):
            raise ValueError("One shape is required for each coefficient vector")
        terms = self.radial(*key)
        out = np.empty(len(z))
        for start in range(0, len(z), 16):
            sl = slice(start, start + 16)
            fields = coefficients(terms, z[sl]) @ self.angular
            for field, i in zip(fields, indices[sl], strict=True):
                field += self.trend(key[0], int(i))
            out[sl] = integrate(fields, self.log_area)
        if not np.all(np.isfinite(out)):
            raise FloatingPointError("Non-finite integrated volume")
        return out


class Refine:
    def __init__(self, continuation):
        self.disks = [Disk(continuation, lev) for lev in LEVELS]

    def __call__(self, key, indices, z):
        coarse, fine = [d.evaluate(key, indices, z) for d in self.disks[:2]]
        selected = np.abs(fine - coarse) > TOL
        final = fine.copy()
        if np.any(selected):
            final[selected] = self.disks[2].evaluate(key, indices[selected], z[selected])
        return SimpleNamespace(
            coarse=coarse, fine=fine, selected=selected, final=final, failed=np.abs(fine - final) > TOL
        )
