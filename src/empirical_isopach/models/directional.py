"""Directional thinning with local angular correlations and a rescaled log radius."""
from dataclasses import dataclass
from math import comb

import numpy as np

from ..core.earth import EarthDomain
from . import log_radius

FAMILY = "directional-thinning"
check = log_radius.check
HARMONICS = np.arange(1, 7)
# cos(delta/2)^12 = a0 + sum(a_k cos(k delta)).
A0 = comb(12, 6) / 4096
AMPS = np.array([2 * comb(12, 6-k) / 4096 for k in HARMONICS])
BASIS_SIZE = 1 + 2*len(HARMONICS)


def _basis(theta):
    phase = theta[:, None] * HARMONICS
    return np.column_stack((np.full(len(theta), np.sqrt(A0)),
                            np.sqrt(AMPS)*np.cos(phase), np.sqrt(AMPS)*np.sin(phase)))


def _gap_coefficients(bearings):
    """Convolve directions over 45° from any site with the normalized kernel.

    Integrate each Fourier term exactly over the uncovered arcs. Nearby rays
    cover overlapping angles only once. A site at the vent has no bearing.
    """
    if not len(bearings):
        return np.zeros(BASIS_SIZE)
    angles = np.sort(bearings % (2*np.pi))
    lo = angles + np.pi/4
    hi = np.r_[angles[1:], angles[0] + 2*np.pi] - np.pi/4
    keep = hi > lo + 1.e-14
    width = hi[keep] - lo[keep]
    centre = (hi[keep] + lo[keep])/2
    # Integral of cos(k theta) or sin(k theta) is its midpoint value
    # times width * sinc(k width / 2). The constant term has k = 0.
    k = np.r_[0, HARMONICS, HARMONICS]
    integral = width[:, None] * np.sinc(width[:, None]*k/(2*np.pi))
    return (integral*_basis(centre)).sum(axis=0) / (2*np.pi*A0)


@dataclass(frozen=True)
class DirectionalGeometry:
    core: float
    adjustment: np.ndarray

    def __call__(self, xy, domain, scale, ranges):
        p, r, rim = log_radius._geometry(xy, domain)
        h = np.hypot(scale, self.core)
        basis = _basis(np.arctan2(*p.T))
        # Multiply r / sqrt(1 - (r/R)^2) by exp(basis @ adjustment).
        # Invert that transform back onto the disk. This preserves radial order,
        # leaves the rim fixed, and changes no physical areas or locations.
        warped = r / np.sqrt(1 + rim*np.expm1(-2*(basis @ self.adjustment)))
        q = .5*np.log1p((warped/h)**2)
        taper = np.sqrt(rim)
        angular = basis * (taper*r/np.hypot(r, h))[:, None]
        linear = np.column_stack((np.full_like(r, 3.), 2.25*np.tanh(q/3), 1.5*angular))
        v = p * (taper/np.hypot(r, h/3))[:, None]
        spatial = np.column_stack((q/(1.5*ranges[0]), v/ranges[1]))
        return log_radius._Features(np.log(100.) - 2.75*q, linear, spatial, amplitude=1.)


def fit(data, latitude, *, gap_factor=3.):
    """Fit using only training geometry. A factor of one disables the warp."""
    if not np.isfinite(gap_factor) or not 1 <= gap_factor <= 3:
        raise ValueError("Gap factor must be between one and three")
    p, r, rim = log_radius._geometry(data.xy, EarthDomain.wgs84(latitude))
    angles = np.arctan2(*p[(r > 0) & (rim > 0)].T)
    adjustment = np.log(gap_factor)*_gap_coefficients(angles)
    geometry = DirectionalGeometry(r.min(initial=np.inf), adjustment)
    return log_radius.fit(data, latitude, feature_map=geometry)
