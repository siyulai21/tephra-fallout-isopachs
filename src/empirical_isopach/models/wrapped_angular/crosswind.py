"""Flank thinning on top of Angular Reach + gap thinning.

All bearings are clockwise from north in the unwarped equal-area chart.
There are no artificial observations or coast classifications.
"""
from dataclasses import dataclass

import numpy as np

from ...core.earth import EarthDomain
from . import gap_thinning
from .reach import ANGLE_TOL, CORE_KM, TURN, ProtectedReach, _distance, _Pool, _smooth

NAME = "angular-reach+crosswind"


@dataclass(frozen=True)
class Band:
    radius: float
    axis: float
    centre: float
    half: float
    weight: float


@dataclass(frozen=True)
class Flanks:
    """Integrate directional log losses only while an axis is sampled."""

    earth: EarthDomain
    bands: tuple[Band, ...]

    @classmethod
    def from_training(cls, data, latitude, *, membership=None):
        """Learn a turning axis from positions and thickness within each annulus.

        Optional soft membership can steer one hypothesized lobe. Even a site
        with zero membership protects its own ray against an absence assumption.
        """
        earth = EarthDomain.wgs84(latitude)
        if membership is None:
            membership = np.ones(len(data.xy))
        membership = np.asarray(membership, float)
        if (membership.shape != (len(data.xy),) or not np.all(np.isfinite(membership))
                or np.any((membership < 0.) | (membership > 1.))):
            raise ValueError("Supply a probability for each training site")
        points, index = np.unique(data.xy, axis=0, return_inverse=True)
        index = index.ravel()
        x, y = (points * [1 / earth.axis_scale, earth.axis_scale]).T
        r, a = np.hypot(x, y), np.arctan2(x, y)
        # Use minima at threshold, range centres in log cm. A ceiling
        # protects coverage but cannot establish a downwind direction.
        obs = np.where(data.interval, (data.log_value + data.interval_log_upper) / 2.,
                       np.where(data.censored, np.nan, data.log_value))
        z = np.full(len(points), np.nan)
        share = np.zeros(len(points))
        for j in np.unique(index[np.isfinite(obs)]):
            rows = (index == j) & np.isfinite(obs)
            z[j] = np.median(obs[rows])
            share[j] = np.median(membership[rows])

        bands = []
        for radius in CORE_KM * 2.**(np.arange(25) / 2.):
            if 2 * radius > r.max(initial=0.) or 2 * radius >= .75 * earth.rho_max:
                break
            local = np.isfinite(z) & (r >= radius) & (r <= 4*radius) & (share > 0.)
            if share[local].sum() < 6:
                continue
            u = a[local]
            mass = r[local] * np.exp(.5 * (z[local] - z[local].max())) * share[local]
            density = np.exp(8 * (np.cos(u[:, None] - u) - 1.)).sum(axis=1)
            mass /= np.sqrt(density)
            direction = (mass @ np.exp(1j*u)) / mass.sum()
            axis = np.angle(direction)
            strength = _smooth((abs(direction) - .55) / .3)
            ahead = (r[local] >= 2*radius) & (_distance(u, axis) <= np.pi/6)
            if strength == 0 or share[local][ahead].sum() < 3:
                continue
            rays = np.sort(a[r >= radius])
            widths = np.diff(rays, append=rays[0] + TURN)
            for left, width in zip(rays, widths, strict=True):
                if width <= TURN / 4 + ANGLE_TOL:
                    continue
                centre = left + width/2.
                coverage = _smooth((width - TURN/4) / (TURN/4))
                normal = abs(_distance(centre, axis) - np.pi/2)
                weight = strength * coverage * _smooth((width/2. - normal) / (TURN/6))
                if weight > 0:
                    bands.append(Band(radius, axis, centre, width/2, weight))
        return cls(earth, tuple(bands))

    def summary(self):
        """Report the training support used for each angular correction."""
        return [dict(start_km=b.radius, axis_deg=float(np.degrees(b.axis) % 360.),
                     gap_deg=float(np.degrees(2*b.half)), centre_deg=float(np.degrees(b.centre) % 360.),
                     strength=float(b.weight)) for b in self.bands]

    def pressure(self, xy):
        """Positive natural-log attenuation, bounded by ln 4 and zero at training sites."""
        axis = self.earth.axis_scale
        x, y = (np.asarray(xy) * [1 / axis, axis]).T
        theta, r = np.arctan2(x, y), np.hypot(x, y)
        p = np.zeros(len(r))
        for b in self.bands:
            # Only a loss of slope over [R, 2R]. Never restore lost thickness
            # just because the survey ends. No on/off switch at a shoreline.
            radial = _smooth(np.log2(np.maximum(r / b.radius, 1.)))
            edge = _smooth((b.half - _distance(theta, b.centre) - ANGLE_TOL)
                           / min(np.pi/2, b.half))
            c = np.cos(theta - b.axis)
            cross = (1. - c) * (1. + .7*c)
            p += b.weight * radial * edge * cross
        # Suppress floating-point edge residues. All bearings meet at the rim.
        return np.log(4.) * np.tanh(p/4.) * _smooth(4 * (1. - r/self.earth.rho_max))


def _median(field, xy):
    if hasattr(field, "median"):
        return field.median(xy)
    return field.distribution(xy).quantile(.5)


def handoff(parent, xy, broad, narrow):
    """Blend log medians and bound thin, off-axis growth in the narrow fit."""
    axis = parent.earth.axis_scale
    x, y = (np.asarray(xy) * [1 / axis, axis]).T
    theta = np.arctan2(x, y)
    far = parent.support.far
    centre = np.mean(np.exp(1j*far))
    flank = _smooth((_distance(theta, np.angle(centre)) - np.deg2rad(10)) / np.deg2rad(20))
    # Opposing transects do not identify a unique central bearing.
    flank *= _smooth(abs(centre) / .75)
    ordinary = parent.narrow_weight(xy)
    delayed = parent.narrow_weight(xy, gradual=True)
    thin = _smooth(-.5 * np.logaddexp(2*broad, 2*narrow) / np.log(4.))
    weight = ordinary + thin * (delayed - ordinary)
    excess = .7 * np.logaddexp(0., (narrow - broad) / .7)
    removed = weight * flank * excess * _smooth(-broad / np.log(4.))
    z = broad + weight * (narrow - broad) - removed
    risk = weight * (1. - weight) * (narrow - broad)**2 + removed**2
    return z, weight, risk


@dataclass(frozen=True)
class Crosswind:
    base: object
    flanks: Flanks

    def _predict(self, xy, noise=False, log_sd=0., *, law=False):
        parent = self.base.current if isinstance(self.base, gap_thinning.GapThinning) else self.base
        p = self.flanks.pressure(xy)
        if not isinstance(parent, ProtectedReach):
            if not law:
                return _median(self.base, xy) - p
            return gap_thinning._translate(self.base.distribution(xy, noise, log_sd),
                                           -p, p*p if noise else 0.)
        # Move the two latent distributions to a common median before pooling.
        # Do not let observation noise decide the regional map.
        a = _median(parent.original, xy)
        b = _median(parent.narrow, xy)
        z, w, risk = handoff(parent, xy, a, b)
        if parent is not self.base:
            shift, extra = self.base.gap.adjustment(xy, z, _median(self.base.control, xy))
            z += shift
            risk += extra
        z -= p
        if not law:
            return z

        def align(component, median):
            return gap_thinning._translate(component.distribution(xy, noise, log_sd),
                                           z - median, risk + p*p if noise else 0.)

        return _Pool(align(parent.original, a), align(parent.narrow, b), w)

    def median(self, xy):
        return self._predict(xy)

    def distribution(self, xy, noise=False, log_sd=0.):
        return self._predict(xy, noise, log_sd, law=True)


def correct(base, data, latitude):
    """Use only the training rows that produced this gap-thinning fit."""
    return Crosswind(base, Flanks.from_training(data, latitude))


def fit(data, latitude):
    return correct(gap_thinning.fit(data, latitude), data, latitude)
