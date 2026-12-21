"""Experimental Gaussian process with widening spatial footprints on an authalic sphere."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from ..core.earth import EarthDomain
from . import log_radius
from .wrapped_angular.reach import AngularReach

FAMILY = "gaussian-overlap"
WIDTHS = (.7, .4)
REGIONAL_KM = 32.
RADIAL = .20
TRANSVERSE = .08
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
class _Regional:
    """Gaussian windows with a long axis along the vent-to-site chord."""
    chord: np.ndarray
    radius2: np.ndarray
    transverse2: np.ndarray
    stretch: float
    amplitude: np.ndarray

    def covariance(self, other):
        # Each shape is t I + k x xᵀ. Their sum acts as d I perpendicular
        # to both chords. Use its determinant and inverse in the chord
        # plane without forming a 3 × 3 matrix at every pair of locations.
        t, u = self.transverse2[:, None], other.transverse2
        n, m = self.radius2[:, None], other.radius2
        sx, sy = self.stretch, other.stretch
        d = t + u
        area2 = np.maximum(n*m - (self.chord @ other.chord.T)**2, 0.)
        plane = d*d + d*(sx*n + sy*m) + sx*sy*area2
        delta2 = cdist(self.chord, other.chord, "sqeuclidean")
        distance2 = (d*delta2 + (sx + sy)*area2)/plane
        factor = np.sqrt(8*t*u*np.sqrt((t + sx*n)*(u + sy*m))/(d*plane))
        return self.amplitude[:, None]*other.amplitude * factor * np.exp(-.5*distance2)


@dataclass(frozen=True)
class _Footprints:
    mean: np.ndarray
    linear: np.ndarray
    tilt: np.ndarray
    centre: np.ndarray
    width: np.ndarray
    regional: _Regional | None

    def overlap(self, other):
        # Inner product of unit L2 norm, three-dimensional Gaussian kernels.
        # The prefactor is essential when the two footprint sizes differ.
        spread = self.width[:, None]**2 + other.width**2
        delta2 = cdist(self.centre, other.centre, "sqeuclidean")
        return (2*self.width[:, None]*other.width/spread)**1.5 * np.exp(-.5*delta2/spread)

    def covariance(self, other):
        angular = (1 + self.tilt @ other.tilt.T)/2
        kernel = self.linear @ other.linear.T + self.overlap(other) + 1.5**2 * angular**2
        if self.regional is not None and other.regional is not None:
            kernel += self.regional.covariance(other.regional)
        return kernel

    def variance(self):
        angular = (1 + np.sum(self.tilt**2, axis=1))/2
        base = np.sum(self.linear**2, axis=1) + 1 + 1.5**2 * angular**2
        return base if self.regional is None else base + self.regional.amplitude**2


@dataclass(frozen=True)
class OverlapGeometry:
    core: float
    gap: np.ndarray
    transverse: float | None = None
    reach: AngularReach | None = None

    def __call__(self, xy, domain, scale, width):
        p, r, rim = log_radius._geometry(xy, domain)
        h = np.hypot(self.core, scale)
        # Keep the regional kernel in physical km. Stretching its short
        # windows too would change the width of a supported transect.
        regional = None
        if self.transverse is not None:
            physical = np.column_stack((p*np.sqrt(rim)[:, None], r*r/domain.rho_max))
            t = REGIONAL_KM**2 + (RADIAL*h)**2 + (self.transverse*r)**2
            gate = r*r/(r*r + h*h + (4*REGIONAL_KM)**2)
            regional = _Regional(physical, r*r, t, RADIAL**2 - self.transverse**2, gate)
        if self.reach is not None:
            # Pull back the broad mean and covariance together. Applying
            # the same feature map to train and query preserves a valid GP.
            p = self.reach.transform(p)
            r = np.linalg.norm(p, axis=1)
            rim = np.where(rim > 0, np.maximum(0., 1 - (r/domain.rho_max)**2), 0.)
        q = .5*np.log1p((r/h)**2)
        # Relative to the vent, the 3D chord has length r and one shared
        # antipode. Compress long chords to retain correlation along a ray.
        horizontal = p*np.sqrt(rim)[:, None]
        shrink = np.exp(-.5*q)
        chord = np.column_stack((horizontal, r*r/domain.rho_max))
        centre = chord*shrink[:, None]
        sigma = width*np.hypot(r*shrink, h)
        tilt = horizontal/np.hypot(r, h)[:, None]
        mean = np.log(100.) - 2.75*q - 2.75*np.log(2.)*(tilt @ self.gap)
        linear = np.column_stack((np.full_like(r, 3.), 2.25*np.tanh(q/3)))
        return _Footprints(mean, linear, tilt, centre, sigma, regional)


def fit(data, latitude, *, gap_prior=True, transverse=None, angular_reach=False):
    """Fit on training rows only. The regional residual is off by default.

    Pass transverse=TRANSVERSE for the tested growth rate across a ray
    or transverse=RADIAL for the isotropic control. Both are experimental.
    Optionally deform only the broad process in sparse angular sectors.
    """
    if transverse is not None and not 0 <= transverse <= RADIAL:
        raise ValueError("Transverse growth must lie between zero and radial growth")
    domain = EarthDomain.wgs84(latitude)
    p, r, rim = log_radius._geometry(data.xy, domain)
    bearings = np.arctan2(*p[(r > 0) & (rim > 0)].T)
    gap = _uncovered_moment(bearings) if gap_prior else np.zeros(2)
    reach = AngularReach.from_training(data.xy[rim > 0], domain) if angular_reach else None
    geometry = OverlapGeometry(r.min(initial=np.inf), gap, transverse, reach)
    return log_radius.fit(data, latitude, feature_map=geometry, spatial_ranges=WIDTHS)
