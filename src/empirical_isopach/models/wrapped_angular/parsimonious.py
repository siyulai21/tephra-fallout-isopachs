"""A conservative extrapolation scenario for an observed transport corridor."""
from dataclasses import replace

import numpy as np

from . import gap_thinning
from .crosswind import Crosswind, Flanks
from .reach import ANGLE_TOL, CORE_KM, _distance, _smooth

NAME = "angular-reach+regional-flanks"


class RegionalFlanks(Flanks):
    """Steepen empty flanks and the back of the deposit, conditional on axial data."""

    @classmethod
    def from_training(cls, data, latitude, *, membership=None):
        learned = super().from_training(data, latitude, membership=membership)
        axis = learned.earth.axis_scale
        x, y = (data.xy * [1. / axis, axis]).T
        theta, r = np.arctan2(x, y), np.hypot(x, y)
        positive = ~data.censored | data.interval
        if membership is not None:
            positive &= np.asarray(membership) >= .5
        active = []
        for b in learned.bands:
            # Neither the rim nor a pair of distant side traverses alone
            # establishes continuing forward sampling. The parent test
            # already needs three effective sites within 30 degrees.
            if b.radius < 2 * CORE_KM:
                continue
            ahead = positive & (r >= 2*b.radius) & (r <= 4*b.radius)
            if not np.any(_distance(theta[ahead], b.axis) <= np.pi/12 + ANGLE_TOL):
                continue
            regional = _smooth(np.log2(b.radius / CORE_KM) / 2.)
            active.append(replace(b, weight=b.weight * regional))
        return cls(learned.earth, tuple(active))

    def pressure(self, xy):
        """Bounded accumulated log loss. No continued steepening beyond support."""
        axis = self.earth.axis_scale
        x, y = (np.asarray(xy) * [1. / axis, axis]).T
        theta, r = np.arctan2(x, y), np.hypot(x, y)
        p = np.zeros(len(theta))
        for b in self.bands:
            radial = _smooth(np.log2(np.maximum(r / b.radius, 1.)))
            # Smooth periodic distance inside the gap. Normalise its slope
            # at the edge without dividing by a vanishing sine in broad gaps.
            delta = np.cos(theta - b.centre) - np.cos(b.half)
            inside = np.maximum(delta - ANGLE_TOL, 0.) / max(.8, np.sin(b.half))
            edge = -np.expm1(-2. * inside**2)
            # Protect the forward axis. Maintain attenuation around
            # the entire back shoulder, including at 180 degrees.
            side = -np.expm1(4. * (np.cos(theta - b.axis) - 1.))
            p += b.weight * radial * edge * side
        return np.log(32.) * np.tanh(p / 3.) * _smooth(4. * (1. - r/self.earth.rho_max))


def fit(data, latitude):
    """Retain the gap-thinning field and the crosswind transport handoff."""
    return Crosswind(gap_thinning.fit(data, latitude), RegionalFlanks.from_training(data, latitude))
