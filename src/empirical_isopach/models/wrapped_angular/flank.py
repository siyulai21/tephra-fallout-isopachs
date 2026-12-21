"""Experimental, training-only angular support for the wrapped field."""

from dataclasses import dataclass, replace

import numpy as np

from ...core.earth import EarthDomain


FAMILY = "sparse-flank"
ANGLE = np.arange(24) * (np.pi / 12)
DIRECTIONS = np.column_stack((np.sin(ANGLE), np.cos(ANGLE)))


@dataclass(frozen=True)
class Flank:
    scale: float
    deficit: tuple[float, ...]

    def __post_init__(self):
        # The dispersed envelope assumes that this term only attenuates.
        values = np.asarray(self.deficit)
        if (not np.isfinite(self.scale) or self.scale <= 0 or values.shape != ANGLE.shape
                or not np.all((0. <= values) & (values <= 1.))):
            raise ValueError("Invalid sparse flank scale or deficit")

    @classmethod
    def from_training(cls, xy, axis):
        """Estimate angular coverage independently of the number of sites along each ray."""
        points = np.unique(np.asarray(xy) * [1. / axis, axis], axis=0)
        radius = np.linalg.norm(points, axis=1)
        off = radius > 0.
        if not off.any():
            return None
        angles = np.arctan2(*points[off].T)
        # Midpoints in each 15 degree arc. Apply a raised cosine to distance
        # from the closest observed bearing, including across the north seam.
        probes = ANGLE[:, None] + np.deg2rad(2.5 * (np.arange(6) - 2.5))
        delta = (probes[:, :, None] - angles + np.pi) % (2 * np.pi) - np.pi
        nearest = np.min(np.abs(delta), axis=2)
        fraction = np.clip(np.degrees(nearest) / 15 - .5, 0., 1.)
        gap = (.5 - .5 * np.cos(np.pi * fraction)).mean(axis=1)
        smooth = (2 * gap + np.roll(gap, 1) + np.roll(gap, -1)) / 4
        contrast = smooth - smooth.min()
        if contrast.max() < 1.e-12:
            return None
        return cls(max(3., float(np.median(radius[off]))), tuple(contrast))

    def terms(self, points, *, residual=False):
        """Return the angular attenuation and optional independent Gaussian features."""
        r2 = np.sum(points**2, axis=1)
        t = r2 / (self.scale**2 + r2)
        rim2 = np.maximum(0., 1. - r2 / (2 * 6371.007180918)**2)
        rim2[rim2 < 1.e-13] = 0.
        cosine = (points @ DIRECTIONS.T) / np.sqrt(np.maximum(r2, 1.e-20))[:, None]
        kernel = np.exp(4. * cosine)
        contrast = (kernel @ self.deficit) / kernel.sum(axis=1)
        amount = t * rim2 * contrast
        if not residual:
            return amount
        local = 4 * t * (1 - t) * rim2 * max(self.deficit)
        sd = np.hypot(np.log(4.) * amount, np.log(2.) * local)
        features = np.exp(9. * cosine)
        return amount, features * (sd / np.linalg.norm(features, axis=1))[:, None]


def fit(data, latitude, *, transport=None):
    """Fit the experimental prior with the ordinary wrapped likelihood and support policy."""
    from .fitting import condition
    from .geometry import DEFAULT_CONTINUATION, Continuation
    from .regional import Posterior

    if not len(data.xy) or np.any(data.lower_censored & ~data.interval):
        raise ValueError("Supply training rows with the reported-minimum fitting policy applied")
    axis = EarthDomain.wgs84(latitude).axis_scale
    flank = Flank.from_training(data.xy, axis)
    mode = transport or DEFAULT_CONTINUATION
    if flank is None:
        return condition(data, latitude, continuation=mode)
    parent = Continuation.from_training(mode, data.xy, axis)
    return Posterior.fit(data, latitude, continuation=replace(parent, flank=flank))
