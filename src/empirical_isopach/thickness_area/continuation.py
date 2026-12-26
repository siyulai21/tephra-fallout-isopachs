"""Retain a field's spatial ordering and impose its outer exponential on the map."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import roots_legendre

from .area_laws import exponential_integral
from .contours import rank_table, select_ranks, superlevels


def _areas(field, levels):
    """Superlevel areas at ascending log cm, including holes and detached patches.

    Use the same angular quadrature as contours.superlevels. A radial cell
    contributes its whole area through the lower endpoint. Enumerate only
    the levels between endpoints when integrating partial annuli.
    """
    z = field.log10_cm * np.log(10.)
    delta = np.roll(z, -1, axis=1) - z
    r = np.repeat(field.radii[:-1], z.shape[1])
    dr = np.repeat(np.diff(field.radii), z.shape[1])
    area = dr * (r + dr / 2.)
    result = np.zeros(len(levels))
    for node, weight in zip(*roots_legendre(4), strict=True):
        sample = z + (.5 + .5 * node) * delta
        a, b = sample[:-1].ravel(), sample[1:].ravel()
        lo = np.searchsorted(levels, np.minimum(a, b), side="right")
        hi = np.searchsorted(levels, np.maximum(a, b), side="right")
        full = np.bincount(lo, weights=area, minlength=len(levels) + 1)
        counts = hi - lo
        cell = np.repeat(np.arange(len(lo)), counts)
        index = np.arange(len(cell)) + np.repeat(hi - counts.cumsum(), counts)
        fraction = (levels[index] - a[cell]) / (b[cell] - a[cell])
        width = dr[cell] * fraction
        left = width * (r[cell] + width / 2.)
        partial = np.where(a[cell] > b[cell], left, area[cell] - left)
        result += weight * (full[::-1].cumsum()[::-1][1:]
                            + np.bincount(index, weights=partial, minlength=len(levels)))
    return result * np.pi / z.shape[1]


@dataclass(frozen=True)
class Continuation:
    screen: str
    ranks: tuple[int, ...]
    rate: float
    anchor_cm: float
    start_km: float
    core_km3: float
    tail_km3: float
    log_cm: np.ndarray
    sqrt_area: np.ndarray

    def apply(self, values):
        """Transform natural log cm. Leave all columns at or above the join intact."""
        join = np.log(self.anchor_cm)
        distance = np.interp(values, self.log_cm, self.sqrt_area) - self.start_km
        return np.where(values >= join, values, join - self.rate * distance)

    def project(self, field):
        """Sample the transformed map at the original field nodes."""
        z = self.apply(field.log10_cm * np.log(10.)) / np.log(10.)
        return replace(field, log10_cm=np.where(field.log10_cm >= np.log10(self.anchor_cm),
                                               field.log10_cm, z))


def estimate(field, data, *, protect):
    """Return a local exponential below 100 µm or abstain at an open rim.

    The contour screen supplies evidence metadata and a ceiling on the
    join. The slope comes from the shape itself, never an external volume.
    Protect is the lowest fitted natural log cm at positive positions.
    """
    if not np.isfinite(protect):
        raise ValueError("Protection needs a finite log thickness")
    n, m = field.log10_cm.shape
    if (n < 5 or m < 4 or n % 2 == 0 or m % 2 or field.radii[0] != 0.
            or not np.isfinite(field.radii).all() or np.any(np.diff(field.radii) <= 0.)
            or not np.isfinite(field.log10_cm).all()):
        raise ValueError("Use a finite polar grid with odd radial and even angular counts")
    table, _, _ = rank_table(field, data)
    join = min(protect, np.log(.01))
    ranks = ()
    for screen, fraction in (("survey-majority", .5), ("site-brackets-only", 0.)):
        rows = select_ranks(table, fraction)
        if len(rows):
            band = table.iloc[rows]
            ranks = tuple(band["rank"])
            join = min(join, np.log(band.iloc[0].thickness_cm))
            break
    else:
        screen = "geometry-only"

    if join <= max(np.log(np.finfo(float).tiny), field.log10_cm[-1].max() * np.log(10.)):
        return None, table
    step = min(np.log(2.), (field.log10_cm.max() * np.log(10.) - join) / 2.)
    if step <= 0.:
        return None, table
    # Secant on the last inward octave. These two contours are model
    # evaluations, even when the thicker ranks passed the survey screen.
    areas, enclosed, _ = superlevels(field, np.exp([join, join + step]))
    start, inner = np.sqrt(areas)
    if inner >= start:
        return None, table
    rate = step / (start - inner)
    if not np.isfinite(rate) or rate <= 0.:
        return None, table
    stop = np.sqrt(np.pi) * field.radii[-1]
    tail = exponential_integral(join, start, stop, rate)
    # Resolve the join densely, even when remote values span thousands of log units.
    drop = join - field.log10_cm.min() * np.log(10.)
    levels = join - np.expm1(np.linspace(np.log1p(drop), 0., 2049))
    roots = np.sqrt(_areas(field, levels))
    roots[-1] = start
    return Continuation(screen, ranks, rate, np.exp(join), start, enclosed[0], tail,
                        levels, np.maximum.accumulate(roots[::-1])[::-1]), table
