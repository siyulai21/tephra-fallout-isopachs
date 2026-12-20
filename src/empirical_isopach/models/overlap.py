"""Experimental Gaussian process with widening spatial footprints on an authalic sphere."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from ..core.earth import EarthDomain
from . import log_radius

FAMILY = "gaussian-overlap"
WIDTHS = (.7, .4)
check = log_radius.check


def _uncovered_moment(bearings):
    """Half the integral of unit directions over arcs farther than 45° from any site."""
    if not len(bearings):
        return np.zeros(2)
    angles = np.sort(bearings % (2*np.pi))
    lo = angles + np.pi/4
    hi = np.r_[angles[1:], angles[0] + 2*np.pi] - np.pi/4
    half = np.maximum(hi - lo, 0.) / 2
    centre = (lo + hi)/2
    return np.sin(half) @ np.column_stack((np.sin(centre), np.cos(centre)))


@dataclass(frozen=True)
class _Footprints:
    mean: np.ndarray
    linear: np.ndarray
    tilt: np.ndarray
    centre: np.ndarray
    width: np.ndarray

    def overlap(self, other):
        # Inner product of unit L2 norm, three-dimensional Gaussian kernels.
        # The prefactor is essential when the two footprint sizes differ.
        spread = self.width[:, None]**2 + other.width**2
        delta2 = cdist(self.centre, other.centre, "sqeuclidean")
        return (2*self.width[:, None]*other.width/spread)**1.5 * np.exp(-.5*delta2/spread)

    def covariance(self, other):
        angular = (1 + self.tilt @ other.tilt.T)/2
        return self.linear @ other.linear.T + self.overlap(other) + 1.5**2 * angular**2

    def variance(self):
        angular = (1 + np.sum(self.tilt**2, axis=1))/2
        return np.sum(self.linear**2, axis=1) + 1 + 1.5**2 * angular**2


@dataclass(frozen=True)
class OverlapGeometry:
    core: float
    gap: np.ndarray

    def __call__(self, xy, domain, scale, width):
        p, r, rim = log_radius._geometry(xy, domain)
        h = np.hypot(self.core, scale)
        q = .5*np.log1p((r/h)**2)
        # Relative to the vent, the 3D chord has length r and one shared
        # antipode. Compress long chords to retain correlation along a ray.
        horizontal = p*np.sqrt(rim)[:, None]
        shrink = np.exp(-.5*q)
        centre = np.column_stack((horizontal, r*r/domain.rho_max))*shrink[:, None]
        sigma = width*np.hypot(r*shrink, h)
        tilt = horizontal/np.hypot(r, h)[:, None]
        mean = np.log(100.) - 2.75*q - 2.75*np.log(2.)*(tilt @ self.gap)
        linear = np.column_stack((np.full_like(r, 3.), 2.25*np.tanh(q/3)))
        return _Footprints(mean, linear, tilt, centre, sigma)


def fit(data, latitude, *, gap_prior=True):
    """Use a training-only dipole in the mean. No gap supplies a likelihood term."""
    p, r, rim = log_radius._geometry(data.xy, EarthDomain.wgs84(latitude))
    bearings = np.arctan2(*p[(r > 0) & (rim > 0)].T)
    gap = _uncovered_moment(bearings) if gap_prior else np.zeros(2)
    geometry = OverlapGeometry(r.min(initial=np.inf), gap)
    return log_radius.fit(data, latitude, feature_map=geometry, spatial_ranges=WIDTHS)
