"""Area-order projection of SPS tails, with a common finite-Earth domain."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import roots_legendre

from ..thickness_area.area_laws import exponential_integral
from ..thickness_area.contours import rank_table, superlevels
from ..thickness_area.terminal import profile_drop, segmented_drop, segmented_tail, terminal_estimate
from ..visualization.deposit_field import PolarField


# Angular quadrature matching contours.superlevels. Adapted from the
# exploratory phase continuation in 2ffc38c0.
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
class Component:
    """The native log interpolant and its monotone change of thickness."""

    name: str
    owner: str
    field: PolarField
    observations: object
    direct_km3: float
    terminal: dict
    levels: np.ndarray
    roots: np.ndarray

    def project(self, z):
        top = self.levels[-1]
        distance = np.interp(z, self.levels, self.roots) - self.roots[-1]
        drop = self.terminal["rate_per_km"] * distance
        if "profile" in self.terminal:
            drop = profile_drop(self.terminal, distance)
        elif self.terminal.get("segmented"):
            drop = segmented_drop(drop)
        return np.where(z >= top, z, top - drop)

    def segmented(self):
        stop = np.sqrt(np.pi) * self.field.radii[-1]
        return replace(self, terminal=segmented_tail(self.terminal, stop))

    def logs(self, xy, *, native=False):
        z = self.field.at_xy(*np.asarray(xy).T) * np.log(10.)
        return z if native else self.project(z)

    def grid(self, offset=0.):
        z = self.project(self.field.log10_cm * np.log(10.))
        return replace(self.field, log10_cm=(z + offset) / np.log(10.))

    def volume(self, offset=0.):
        return float(np.exp(offset) * self.terminal["volume_km3"])


def _short_band(field, table, stop):
    """One bracket is an anchor, never independent evidence for a distal slope."""
    good = (table.area_refinement <= .05) & ~table.reaches_earth_rim
    rows = table[good & (table.thicker_sites >= 1) & (table.thinner_sites >= 1)]
    if rows.empty:
        return None
    a = rows.iloc[0]
    x, t = float(a.sqrt_area_km), float(a.thickness_cm)
    headroom = field.log10_cm.max() * np.log(10.) - np.log(t)
    # Use at most one doubling and avoid the nearly flat peak.
    step = min(np.log(2.), .5 * headroom)
    if step <= 0. or not 0 < x < stop:
        return None
    inner = [t * np.exp(step)]
    fine = superlevels(field, inner)[0][0]
    coarse = replace(field, radii=field.radii[::2], log10_cm=field.log10_cm[::2, ::2])
    check = superlevels(coarse, inner)[0][0]
    if not 0. < fine < x*x or abs(check/fine - 1.) > .05:
        return None
    rate = step / (x - np.sqrt(fine))
    tail = exponential_integral(np.log(t), x, stop, rate)
    return dict(screen="model-slope", outer_cm=t, outer_sqrt_area_km=x,
                inner_cm=inner[0], ranks=1, rate_per_km=rate,
                thicker_sites=int(a.thicker_sites), thinner_sites=int(a.thinner_sites),
                mapped_core_km3=a.enclosed_km3, distal_km3=tail, volume_km3=a.enclosed_km3 + tail)


def bracketed(table):
    """Only an observed finite upper endpoint can establish the thin side."""
    return table.assign(thinner_sites=table.bounded_thinner_sites)


def project(name, owner, field, data, *, allow_short=True):
    """Change the marginal distribution of thickness below a supported anchor.

    At any native log thickness z, x(z) is the square root of the area above
    z, including all disconnected patches. Keeping its rank fixes the area
    of each transformed isopach without drawing a new spatial boundary.
    """
    table, direct, _ = rank_table(field, data)
    stop = np.sqrt(np.pi) * field.radii[-1]
    observed = bracketed(table)
    estimate = terminal_estimate(observed, stop)
    if estimate is None and allow_short:
        estimate = _short_band(field, observed, stop)
    if estimate is None and data.reported_minimum.any():
        # No finite thin-side bracket. Use a conditional model slope within
        # the sampled extent, and do not claim any measured outside station.
        estimate = terminal_estimate(table, stop)
        if estimate is None and allow_short:
            estimate = _short_band(field, table, stop)
        if estimate is not None:
            estimate.update(screen="one-sided scenario", thinner_sites=0, bracketed_ranks=0)
    if estimate is None:
        return None
    levels, roots = projection_grid(field, estimate)
    return Component(name, owner, field, data, float(direct), estimate, levels, roots)


def projection_grid(field, estimate):
    """Tabulate the inverse area map anchored at the chosen join."""
    top = np.log(estimate["outer_cm"])
    drop = top - field.log10_cm.min() * np.log(10.)
    # Sample the join densely even when remote values span thousands of log units.
    levels = top - np.expm1(np.linspace(np.log1p(drop), 0., 2049))
    roots = np.sqrt(_areas(field, levels))
    roots[-1] = estimate["outer_sqrt_area_km"]
    roots = np.maximum.accumulate(roots[::-1])[::-1]
    return levels, roots
