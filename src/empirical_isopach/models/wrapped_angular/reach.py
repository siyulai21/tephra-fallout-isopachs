"""Experimental distance deformation across large, poorly sampled angular sectors."""

from dataclasses import dataclass, replace

import numpy as np

from ...core.earth import EarthDomain

FAMILY = "angular-reach"
TURN = 2 * np.pi
ANGLE_TOL = 1.e-10
CORE_KM = 3.0


@dataclass(frozen=True)
class AngularReach:
    """Circular bumps (centre in radians, concentration, strength) in physical space."""

    bumps: tuple[tuple[float, float, float], ...]
    rim_km: float

    @classmethod
    def from_training(cls, xy, earth):
        """Use only bearing coverage. A single isolated ray can weaken a gap."""
        p = np.asarray(xy) * [1 / earth.axis_scale, earth.axis_scale]
        angles = np.sort(np.arctan2(*p[np.any(p != 0, axis=1)].T))
        # Coalesce adjacent bearings, including the pair across the ±π seam.
        rays = angles[np.diff(angles, prepend=angles[-1:] - TURN) > ANGLE_TOL]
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


def fit(data, latitude):
    """Condition on all training rows with bed covariance in the original coordinates."""
    from .fitting import condition
    from .geometry import DEFAULT_CONTINUATION, Continuation
    from .regional import Posterior

    if not len(data.xy) or np.any(data.lower_censored & ~data.interval):
        raise ValueError("Supply training rows after applying the reported-minimum policy")
    earth = EarthDomain.wgs84(latitude)
    reach = AngularReach.from_training(data.xy, earth)
    if reach is None:
        return condition(data, latitude)
    parent = Continuation.from_training(DEFAULT_CONTINUATION, data.xy, earth.axis_scale)
    return Posterior.fit(data, latitude, continuation=replace(parent, reach=reach))
