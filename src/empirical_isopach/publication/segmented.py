"""Attach the published thickness–area law to the native SPS level sets."""

from dataclasses import replace

import numpy as np

from ..joint_sps.continuation import _areas
from ..thickness_area.terminal import GROWTH, SEGMENTED, STEP, profile_drop
from ..visualization.deposit_field import PolarField


def target_root(cm, estimate):
    """Invert the piecewise exponential in sqrt(km²), before the Earth cap."""
    if not np.all(np.isfinite(cm)) or np.any(np.asarray(cm) <= 0):
        raise ValueError("Expected a finite positive thickness")
    join, rate = estimate["outer_cm"], estimate["rate_per_km"]
    drop = np.log(join) - np.log(cm)
    if np.any(drop < 0):
        raise ValueError("Only extrapolate outside the anchor")
    if "profile" in estimate:
        distances, drops = estimate["profile"]
        return estimate["outer_sqrt_area_km"] + np.interp(drop, drops, distances, right=np.inf)
    n = np.floor(drop / STEP)
    stretch = GROWTH**n
    distance = STEP * (stretch - 1) / (GROWTH - 1) + (drop - n * STEP) * stretch
    return estimate["outer_sqrt_area_km"] + distance / rate


class SegmentedMap(PolarField):
    """Evaluate the native interpolant first, then change thickness at its area rank.

    For tracing, invert this same transformation and contour the original grid.
    Rescaling coordinates could move an axis or connect separate patches.
    """
    def __init__(self, field, estimate, *, ranks=None):
        if estimate["method"] != SEGMENTED:
            raise ValueError("Expected an anchored segmented exponential")
        self.native = field
        self.estimate = estimate
        self.top = np.log(estimate["outer_cm"])
        self.start = estimate["outer_sqrt_area_km"]
        self.rate = estimate["rate_per_km"]
        self.stop = np.sqrt(np.pi) * field.radii[-1]
        if not (0 < self.start < self.stop and 0 < self.rate < np.inf):
            raise ValueError("Invalid segmented map anchor")
        extent = self.top - field.log10_cm.min() * np.log(10.)
        if not np.isfinite(extent) or extent <= 0:
            raise ValueError("Anchor outside the grid range")
        if ranks is None:
            self.log_levels = self.top - np.expm1(np.linspace(np.log1p(extent), 0., 4097))
            roots = np.sqrt(_areas(field, self.log_levels))
        else:
            self.log_levels, roots = ranks
            roots = roots.copy()
        if not np.isclose(roots[-1], self.start, rtol=1.e-8):
            raise ValueError("Volume anchor belongs to another surface")
        roots[-1] = self.start
        self.roots = np.maximum.accumulate(roots[::-1])[::-1]
        super().__init__(field.radii, self.transform(field.log10_cm), field.axis)

    @classmethod
    def from_component(cls, component, offset):
        """Invert the exact rank table used by the fitted component.

        A global log multiplier moves the join and all native thresholds by
        the same amount. The area ranks and the exponential rate are fixed.
        """
        native = replace(component.field, log10_cm=component.field.log10_cm + offset / np.log(10.))
        join = component.terminal["outer_cm"] * np.exp(offset)
        return cls(native, dict(component.terminal, outer_cm=join),
                   ranks=(component.levels + offset, component.roots))

    def transform(self, log10_cm):
        z = np.asarray(log10_cm) * np.log(10.)
        distance = np.interp(z, self.log_levels, self.roots) - self.start
        tail = (self.top - profile_drop(self.estimate, distance)) / np.log(10.)
        return np.where(z >= self.top, log10_cm, tail)

    def native_cm(self, cm):
        """Native SPS threshold at the requested thickness, for all patches together."""
        if cm >= self.estimate["outer_cm"]:
            return cm
        x = target_root(cm, self.estimate)
        if x >= self.stop:
            # The complete Earth exceeds this level. There is no finite outer ring.
            return 0.
        return float(np.exp(np.interp(x, self.roots[::-1], self.log_levels[::-1])))

    def at_xy(self, x, y):
        return self.transform(self.native.at_xy(x, y))

    def outer_crossings(self, cm):
        value = self.native_cm(cm)
        if value == 0.:
            return np.full_like(self.angles, self.radii[-1])
        return self.native.outer_crossings(value)

    def area(self, cm, **kwargs):
        value = self.native_cm(cm)
        return self.native.area(value, **kwargs) if value else self.stop**2


def displayed(field, estimate):
    if not estimate or estimate.get("method") != SEGMENTED:
        return field
    return SegmentedMap(field, estimate)
