"""Transfer broad changes in thinning without copying sharp crosswind structure."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ...core.distributions import Marginals
from ...core.earth import EarthDomain
from ...core.mixture_quantiles import quantiles
from ...core.numerics import current_backend
from .geometry import BANDS
from .reach import ANGLE_TOL, TURN, _distance, _Pool, _smooth

if TYPE_CHECKING:
    from .regional import Posterior


KAPPA = 4.


def protected_arcs(rays):
    """Union of Angular Reach's empty and single-ray arcs, including across north."""
    steps = np.diff(rays, append=rays[0] + TURN)
    pair = steps + np.roll(steps, -1) > TURN / 3 + ANGLE_TOL
    covered = pair | np.roll(pair, 1)
    if covered.all():
        return ((0., TURN),)
    arcs = []
    for i in np.flatnonzero(covered & ~np.roll(covered, 1)):
        j = i
        while covered[j % len(rays)]:
            j += 1
        width = (rays[j % len(rays)] - rays[i]) % TURN
        arcs.append((rays[i] + width / 2, width))
    return tuple(arcs)


def _kernel(theta, rays):
    return np.exp(KAPPA * (np.cos(theta[:, None] - rays) - 1.))


def _median(law):
    # Use the pool's plateau guard even under reference arithmetic.
    return quantiles(law, [.5])[0]


def _shift(law, offset):
    return Marginals(law.weights, law.means + offset, law.variances)


@dataclass(frozen=True)
class TransportTrend:
    """Two predictive laws aligned at a common, smoothly varying latent median."""

    original: "Posterior"
    narrow: "Posterior"
    earth: EarthDomain
    rays: np.ndarray
    rings: np.ndarray
    difference: np.ndarray
    density: np.ndarray
    gaps: tuple[tuple[float, float], ...]

    @classmethod
    def from_training(cls, original, narrow, earth, rays, gaps, xy):
        axis = earth.axis_scale
        radius = np.hypot(*(xy * [1 / axis, axis]).T).max()
        rings = radius * np.array([.5, 1., 2., 4.])
        rings = rings[rings < earth.rho_max]
        directions = np.column_stack((axis * np.sin(rays), np.cos(rays) / axis))
        points = (rings[:, None, None] * directions).reshape(-1, 2)

        def sample(field):
            return np.concatenate([_median(field.distribution(points[i:i+128]))
                                   for i in range(0, len(points), 128)])

        difference = (sample(narrow) - sample(original)).reshape(len(rings), len(rays))
        # A tightly sampled traverse should not dominate a regional average.
        density = np.concatenate([_kernel(rays[i:i+128], rays).sum(axis=1)
                                  for i in range(0, len(rays), 128)])
        return cls(original, narrow, earth, rays, rings, difference, density, gaps)

    def adjustment(self, xy):
        """Return log-cm shift and narrow mixing weight in physical coordinates."""
        axis = self.earth.axis_scale
        x, y = (np.asarray(xy) * [1 / axis, axis]).T
        theta, r = np.arctan2(x, y), np.hypot(x, y)
        radius = 2. * self.rings[0]
        gate = _smooth(np.minimum(r, self.earth.rho_max - r) / min(BANDS[2], radius / 4.))
        for centre, width in self.gaps:
            shoulder = min(TURN / 6., (TURN - width) / 2. - ANGLE_TOL)
            # Attenuate corridors narrower than two kernel scales so the
            # maximum change decays quadratically as their width vanishes.
            gate *= _smooth(shoulder * np.sqrt(KAPPA))
            gate *= _smooth((_distance(theta, centre) - width / 2. - ANGLE_TOL) / shoulder)

        # Broad circular smoothing, shrinking where nearby rays are scarce.
        angular = _kernel(theta, self.rays) / self.density
        angular /= np.hypot(angular.sum(axis=1, keepdims=True), .25)
        # Normalize in log space so even the innermost query has a finite weight.
        distance = np.log2(np.maximum(r[:, None], np.finfo(float).tiny)) - np.log2(self.rings)
        log_w = -np.square(distance)
        radial = np.exp(log_w - log_w.max(axis=1, keepdims=True))
        radial /= radial.sum(axis=1, keepdims=True)
        trend = ((angular @ self.difference.T) * radial).sum(axis=1)
        # At most a factor two at the training edge, four in the far tail.
        # Bound the trend before the radial taper. Scaling the tanh argument
        # by a vanishing local limit can turn gentle sign changes into kinks.
        taper = r**4 / (radius**4 + r**4)
        shift = taper * np.log(4.) * np.tanh(trend / np.log(4.))
        return gate * shift, .5 * gate

    def median(self, xy):
        """Both shifted latent CDFs cross 0.5 here, regardless of mixing weight."""
        law = self.original.distribution(xy)
        shift, weight = self.adjustment(xy)
        centre = _median(law)
        if not current_backend().guarded and np.any(weight == 0.):
            # At a protected site the unmodified parent supplies the quantile.
            centre = np.where(weight == 0., law.quantile(.5), centre)
        return centre + shift

    def distribution(self, xy, noise=False, log_sd=0.):
        shift, weight = self.adjustment(xy)
        if not weight.any():
            return self.original.distribution(xy, noise, log_sd)
        a, b = self.original.distribution(xy), self.narrow.distribution(xy)
        align = _median(a) - _median(b)
        if noise:
            # Apply the same latent shift to the noisy laws. Bed scatter and
            # site uncertainty must not determine the regional surface.
            a = self.original.distribution(xy, True, log_sd)
            b = self.narrow.distribution(xy, True, log_sd)
        return _Pool(_shift(a, shift), _shift(b, shift + align), weight)
