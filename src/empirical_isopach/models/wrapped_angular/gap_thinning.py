"""One-sided thinning for a wide, completely unsampled angular sector."""

from dataclasses import dataclass

import numpy as np

from ...core.distributions import Marginals
from ...core.earth import EarthDomain
from . import reach
from .fitting import condition
from .reach import ANGLE_TOL, CORE_KM, TURN, AngularReach, _distance, _Pool, _smooth
from .regional import Posterior
from .trend import TransportTrend

NAME = "angular-reach+gap-thinning"


@dataclass(frozen=True)
class Gap:
    earth: EarthDomain
    centre: float
    width: float

    @classmethod
    def from_training(cls, xy, earth):
        rays = AngularReach.directions(xy, earth)
        if len(rays) < 4:
            return None
        steps = np.diff(rays, append=rays[0] + TURN)
        i = steps.argmax()
        # At most one empty sector can exceed half a turn. A single
        # intervening station splits it, irrespective of its thickness.
        if steps[i] <= np.pi + ANGLE_TOL:
            return None
        return cls(earth, rays[i] + steps[i] / 2., steps[i])

    def adjustment(self, xy, current, control):
        """Return the latent log shift and additional new-bed variance."""
        axis = self.earth.axis_scale
        x, y = (np.asarray(xy) * [1. / axis, axis]).T
        angle = _distance(np.arctan2(x, y), self.centre)
        r = np.hypot(x, y)
        distance = np.minimum(r, np.maximum(0., self.earth.rho_max - r))
        radial = distance**2 / (distance**2 + CORE_KM**2)

        # No angular dependence at the vent or antipode. Fade into the
        # sampled side before the opposite bearing, even for a narrow fan.
        half = self.width / 2.
        shoulder = min(TURN / 12., np.pi - half)
        outside = _smooth((angle - half) / shoulder)
        weight = (1. - radial * outside) * _smooth((self.width - np.pi) / (TURN / 12.))
        inside = np.cos(.5 * np.pi * np.minimum(angle / half, 1.))**2
        # Confine the extra directional contrast to regional distances.
        # One log distance ratio, at most a factor of two in thickness.
        contrast = inside * _smooth(distance / CORE_KM)
        pressure = np.log1p(radial * contrast)

        # Smooth lower envelope. At full weight the resulting median is
        # bounded by both current and control - pressure, including the edges.
        tau = .1 * (1. + contrast)
        difference = current - control
        offset = -weight * tau * np.logaddexp(0., (difference + pressure) / tau)

        # A real lobe may be unsampled. Keep the disagreement between
        # fits even where the primary already thins beyond the bound.
        # Treat warp and extra pressure as independent log-scale risks.
        variance = weight**2 * (difference**2 + pressure**2)
        return offset, variance


def _translate(law, offset, extra_variance):
    """Translate both components of a pool by exactly the same latent correction."""
    def move(component):
        return Marginals(component.weights, component.means + offset,
                         component.variances + extra_variance)

    if isinstance(law, _Pool):
        return _Pool(move(law.original), move(law.narrow), law.weight)
    return move(law)


@dataclass(frozen=True)
class GapThinning:
    current: TransportTrend | reach.ProtectedReach | Posterior
    control: Posterior
    gap: Gap

    def _prediction(self, xy):
        if isinstance(self.current, TransportTrend):
            current = self.current.median(xy)
        else:
            current = self.current.distribution(xy).quantile(.5)
        control = self.control.distribution(xy).quantile(.5)
        shift, extra = self.gap.adjustment(xy, current, control)
        return current, shift, extra

    def median(self, xy):
        current, offset, _ = self._prediction(xy)
        return current + offset

    def distribution(self, xy, noise=False, log_sd=0.):
        _, offset, extra = self._prediction(xy)
        law = self.current.distribution(xy, noise, log_sd)
        return _translate(law, offset, extra if noise else 0.)


def fit(data, latitude):
    """Apply the directional prior after fitting, with no synthetic stations."""
    current = reach.fit(data, latitude, transport=reach.TREND)
    gap = Gap.from_training(data.xy, EarthDomain.wgs84(latitude))
    if gap is None:
        return current
    return GapThinning(current, condition(data, latitude), gap)
