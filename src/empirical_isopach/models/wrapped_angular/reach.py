"""Experimental distance deformation across large, poorly sampled angular sectors."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ...core.earth import EarthDomain
from ...core.distributions import Marginals

if TYPE_CHECKING:
    from .regional import Posterior

FAMILY = "angular-reach"
TURN = 2 * np.pi
ANGLE_TOL = 1.e-10
CORE_KM = 3.0


@dataclass(frozen=True)
class AngularReach:
    """Circular bumps (centre in radians, concentration, strength) in physical space."""

    bumps: tuple[tuple[float, float, float], ...]
    rim_km: float

    def __post_init__(self):
        # The dispersed volume bound requires r' >= r across the physical disk.
        if self.rim_km != EarthDomain.wgs84(0.).rho_max:
            raise ValueError("Angular reach requires the WGS84 equal-area disk")
        for centre, concentration, strength in self.bumps:
            if (not np.isfinite([centre, concentration, strength]).all()
                    or concentration < 0 or not 0 <= strength <= 1):
                raise ValueError("Invalid angular reach bump")

    @staticmethod
    def directions(xy, earth):
        p = np.asarray(xy) * [1 / earth.axis_scale, earth.axis_scale]
        angles = np.sort(np.arctan2(*p[np.any(p != 0, axis=1)].T))
        # Coalesce adjacent bearings, including the pair across the ±π seam.
        return angles[np.diff(angles, prepend=angles[-1:] - TURN) > ANGLE_TOL]

    @classmethod
    def from_training(cls, xy, earth):
        """Use only bearing coverage. A single isolated ray can weaken a gap."""
        rays = cls.directions(xy, earth)
        if len(rays) < 4:
            return None
        cycle = np.r_[rays, rays[:2] + TURN]
        bumps = []
        for i, start in enumerate(rays):
            for count in (1, 2):
                width = cycle[i + count] - start
                if width <= TURN / 3 + ANGLE_TOL:
                    continue
                u = min(1., width / (TURN / 3) - 1.)
                strength = u * u * (3 - 2 * u)
                if count == 2:
                    # A ray near an edge adds little to the adjacent empty arc.
                    fraction = (cycle[i + 1] - start) / width
                    strength *= 2 * fraction * (1 - fraction)
                # Half the peak at one third of the arc width.
                concentration = np.log(2.) / (1 - np.cos(width / 3))
                bumps.append((start + width / 2, concentration, strength))
        return cls(tuple(bumps), earth.rho_max) if bumps else None

    def transform(self, points):
        """Deform regional coordinates only. The centre and antipodal rim stay fixed."""
        x, y = points.T
        theta = np.arctan2(x, y)
        remainder = np.ones(len(theta))
        for centre, concentration, strength in self.bumps:
            remainder *= 1 - strength * np.exp(concentration * (np.cos(theta - centre) - 1))
        r2 = x * x + y * y
        dilation = 1 + (1 - remainder) * r2 / (r2 + CORE_KM**2)
        # Stretch radial odds r / sqrt(R² - r²), preserving radial order.
        ratio = dilation / np.sqrt(1 + (dilation**2 - 1) * (r2 / self.rim_km**2))
        return points * ratio[:, None]


def _smooth(x):
    t = np.clip(x, 0., 1.)
    return t * t * (3. - 2. * t)


@dataclass
class _Pool:
    """A linear pool of predictive distributions, including censored events."""

    original: Marginals
    narrow: Marginals
    weight: np.ndarray

    def cdf(self, values):
        return (1. - self.weight) * self.original.cdf(values) + self.weight * self.narrow.cdf(values)

    def score(self, data):
        with np.errstate(divide="ignore"):
            return np.logaddexp(np.log1p(-self.weight) + self.original.score(data),
                                np.log(self.weight) + self.narrow.score(data))

    def quantile(self, probability):
        return self.quantiles([probability])[0]

    def quantiles(self, probabilities):
        from ...core.mixture_quantiles import quantiles

        # The two models need not have the same components. Pool their
        # probability masses, then invert the full CDF with the plateau guard.
        result = np.empty((len(probabilities), len(self.weight)))
        for w in np.unique(self.weight):
            idx = np.flatnonzero(self.weight == w)
            if w == 0. or w == 1.:
                m = self.original if w == 0. else self.narrow
                law = Marginals(m.weights, m.means[:, idx], m.variances[:, idx])
                result[:, idx] = law.quantiles(probabilities)
            else:
                a, b = self.original, self.narrow
                weights = np.r_[(1. - w) * a.weights, w * b.weights]
                positive = weights > 0.
                law = Marginals(weights[positive],
                                np.vstack((a.means[:, idx], b.means[:, idx]))[positive],
                                np.vstack((a.variances[:, idx], b.variances[:, idx]))[positive])
                result[:, idx] = quantiles(law, probabilities)
        return result


@dataclass
class ProtectedReach:
    """Predictive marginals only. An unsampled half-plane keeps the original angular fit."""

    original: "Posterior"
    narrow: "Posterior"
    gaps: tuple[tuple[float, float], ...]
    earth: EarthDomain

    def narrow_weight(self, xy):
        from .geometry import BANDS

        axis = self.earth.axis_scale
        x, y = (np.asarray(xy) * [1 / axis, axis]).T
        theta, r = np.arctan2(x, y), np.hypot(x, y)
        # Direction must disappear at the vent and at its antipode.
        local = _smooth(np.minimum(r, self.earth.rho_max - r) / BANDS[2])
        weight = np.ones(len(r))
        for centre, width in self.gaps:
            angle = np.abs((theta - centre + np.pi) % TURN - np.pi)
            strength = _smooth((width - TURN / 3) / (TURN / 6))
            # End the transition before the absolute angle wraps at pi.
            shoulder = min(TURN / 6, (TURN - width) / 2 - ANGLE_TOL)
            outside = _smooth((angle - width / 2 - ANGLE_TOL) / shoulder)
            weight *= 1. - strength * (1. - local * outside)
        return weight

    def distribution(self, xy, noise=False, log_sd=0.):
        weight = self.narrow_weight(xy)
        if not weight.any():
            return self.original.distribution(xy, noise, log_sd)
        if np.all(weight == 1.):
            return self.narrow.distribution(xy, noise, log_sd)
        return _Pool(self.original.distribution(xy, noise, log_sd),
                     self.narrow.distribution(xy, noise, log_sd), weight)


def fit(data, latitude, *, transport=None):
    """Stretch the regional mean and covariance together on broad gaps."""
    from .fitting import condition
    from .geometry import DEFAULT_CONTINUATION, NARROW, Continuation
    from .regional import Posterior

    if not len(data.xy) or np.any(data.lower_censored & ~data.interval):
        raise ValueError("Supply training rows after applying the reported-minimum policy")
    earth = EarthDomain.wgs84(latitude)
    reach = AngularReach.from_training(data.xy, earth)
    mode = transport or DEFAULT_CONTINUATION
    if reach is None:
        return condition(data, latitude, continuation=mode)
    parent = Continuation.from_training(mode, data.xy, earth.axis_scale)
    candidate = Posterior.fit(data, latitude, continuation=replace(parent, reach=reach))
    if mode == NARROW:
        # Only actual empty arcs qualify. A radial cutoff or a gap spanning
        # an intervening station cannot by itself suppress the distal model.
        rays = AngularReach.directions(data.xy, earth)
        gaps = tuple((a + width / 2, width) for a, width in zip(rays, np.diff(rays, append=rays[0] + TURN))
                     if width > TURN / 3 + ANGLE_TOL)
        if gaps:
            return ProtectedReach(fit(data, latitude), candidate, gaps, earth)
    return candidate
