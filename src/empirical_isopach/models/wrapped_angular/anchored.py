"""Experimental conditional continuation beyond occupied bearings and radii."""

from dataclasses import dataclass, replace

import numpy as np

from ...core.earth import EarthDomain
from .reach import ANGLE_TOL, TURN

FAMILY = "anchored-reach"
CLEARANCE = np.pi / 8
SUPPORT = np.pi / 3
CORE_KM = 12.0


def open_arcs(points):
    """Partition the open directions into arcs of constant outer support (km).

    Split at the half-turn as well as north. No integration interval can then
    meet two periodic copies of the same raised cosine.
    """
    points = np.asarray(points)
    sites = np.unique(points[np.any(points != 0, axis=1)], axis=0)
    if len(sites) < 4:
        return ()
    angles = np.arctan2(*sites.T)
    radii = np.linalg.norm(sites, axis=1)
    offsets = np.array([-SUPPORT, -CLEARANCE, CLEARANCE, SUPPORT])
    edges = np.unique(np.r_[0., np.pi, TURN, ((angles[:, None] + offsets) % TURN).ravel()])
    arcs = []
    for left, right in zip(edges[:-1], edges[1:]):
        if right - left <= ANGLE_TOL:  # Coincident endpoints across the seam.
            continue
        delta = np.abs(((left + right) / 2 - angles + np.pi) % TURN - np.pi)
        if np.any(delta <= CLEARANCE):
            continue
        height = radii[delta <= SUPPORT].max(initial=0.)
        if arcs and arcs[-1][1] == left and arcs[-1][2] == height and left != np.pi:
            arcs[-1] = arcs[-1][0], right, height
        else:
            arcs.append((left, right, height))
    return tuple(arcs)


def _integral(offset):
    """Antiderivative of the normalized cosine window, centred at zero."""
    u = np.clip(offset / SUPPORT, -1., 1.)
    return (u + np.sin(np.pi * u) / np.pi) / 2


@dataclass(frozen=True)
class AnchoredReach:
    """A single conditional coordinate map shared by all regional realizations."""

    arcs: tuple[tuple[float, float, float], ...]
    drift: tuple[float, float, float]
    rim_km: float

    def transform(self, points):
        """Increase radial odds smoothly, preserving every training coordinate."""
        points = np.asarray(points)
        theta = np.arctan2(*points.T)
        radius = np.linalg.norm(points, axis=1)
        gap = np.zeros_like(radius)
        for left, right, height in self.arcs:
            # A station contributing to the kernel has radius <= height.
            centre = ((left + right) / 2 - theta + np.pi) % TURN - np.pi
            half = (right - left) / 2
            mass = _integral(centre + half) - _integral(centre - half)
            excess = np.maximum(radius - height, 0.)**2
            gap += mass * excess / (excess + height**2 + CORE_KM**2)

        mean, east, north = self.drift
        upwind = (mean - east * np.sin(theta) - north * np.cos(theta)) / 2
        dilation = 1 + np.clip(upwind, 0., 1.) * gap
        ratio = dilation / np.sqrt(1 + (dilation**2 - 1) * (radius / self.rim_km)**2)
        return points * ratio[:, None]


def fit(data, latitude):
    """Use the ordinary posterior once. Only the continuation changes."""
    from .fitting import condition
    from .geometry import SHAPES

    if not len(data.xy):
        raise ValueError("Supply at least one training row")
    posterior = condition(data, latitude)
    earth = EarthDomain.wgs84(latitude)
    arcs = open_arcs(data.xy * [1 / earth.axis_scale, earth.axis_scale])
    if not arcs:
        return posterior

    # Shape indices repeat in the wrapped dilution mixture. Average the
    # opposing transport contrast, without interpreting a gap as a zero.
    indices = np.array([j for _, j, _ in posterior.parts]) % len(SHAPES)
    _, e, a = np.asarray(SHAPES)[indices].T
    w = posterior.weights * e
    drift = (w.sum(), w @ np.sin(a), w @ np.cos(a))
    reach = AnchoredReach(arcs, drift, earth.rho_max)
    posterior.continuation = replace(posterior.continuation, reach=reach)
    return posterior
