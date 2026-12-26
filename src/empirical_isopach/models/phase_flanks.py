"""A conservative outer distance for a separately supported phase or lobe."""
from dataclasses import dataclass

import numpy as np

from .wrapped_angular.parsimonious import RegionalFlanks


@dataclass(frozen=True)
class Guard:
    directions: np.ndarray
    support: np.ndarray
    weights: np.ndarray
    smoothing: float
    regional: RegionalFlanks

    def squared(self, x):
        """Extra squared coordinates in the outer norm, in chart km²."""
        # h * sqrt(h/(h+s)) is convex and increasing on the positive
        # half-line. Its square joins zero with two continuous derivatives.
        h = np.maximum(0., x @ self.directions.T - self.support)
        return (h**3 / (h + self.smoothing)) @ self.weights


def learn(data, earth, membership=None):
    """Keep the observed convex hull and every supported forward ray intact."""
    regional = RegionalFlanks.from_training(data, earth.vent_latitude, membership=membership)
    if not regional.bands:
        return None
    axes = np.array([b.axis for b in regional.bands])
    # Intersect rear half-circles even when the forward corridor crosses north.
    relative = np.angle(np.exp(1j*(axes-axes[0])))
    buffer = np.pi/12
    width = np.pi - np.ptp(relative) - 2.*buffer
    if width <= 0.:
        return None
    theta = axes[0] + relative.max() + np.pi/2 + buffer + np.linspace(0., width, 13)
    normals = np.column_stack((np.sin(theta), np.cos(theta)))
    x = data.xy * [1./earth.axis_scale, earth.axis_scale]
    support = np.maximum(0., (x @ normals.T).max(axis=0))
    # Integrate only inside broad observed gaps. Weaker evidence and
    # a narrower common rear arc both reduce the increase in distance.
    weights = []
    for band in regional.bands:
        delta = np.cos(theta - band.centre) - np.cos(band.half)
        inside = np.maximum(0., delta) / max(.8, np.sin(band.half))
        weights.append(-np.expm1(-2.*inside**2)*band.weight)
    # A single annulus or a weakly directional fan is a poor basis for a
    # strong change. Count distinct radii, including when two gaps coexist.
    radii = {b.radius for b in regional.bands}
    persistence = min(1., len(radii)/3.) * np.mean([b.weight for b in regional.bands])
    weight = np.asarray(weights).mean(axis=0)*4.*width/np.pi*persistence
    active = weight > 0.
    if not active.any():
        return None
    smooth = np.mean(sorted(radii))
    return Guard(normals[active], support[active], weight[active], smooth, regional)
