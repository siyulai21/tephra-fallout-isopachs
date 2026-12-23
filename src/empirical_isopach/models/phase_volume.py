"""Conditional phase allocation based only on evidence-screened area ranks."""

from dataclasses import dataclass

import numpy as np
from pandas import DataFrame
from scipy.optimize import brentq
from scipy.special import roots_legendre, softmax

from ..thickness_area.classical_thinning import Segments, choose_count, exponential_segments, ordered_ranks
from ..thickness_area.contours import rank_table, select_ranks
from ..visualization.deposit_field import PolarField
from .joint_review import sum_grid
from .shared import section_background


@dataclass(frozen=True)
class Band:
    screen: str
    table: DataFrame
    law: Segments
    stop: float

    def volume(self, left=0., right=None):
        """Use the selected exponential on both sides of the fitted band."""
        outer = self.table.iloc[0]
        shift = np.log(outer.thickness_cm) - self.law.predict_log(outer.sqrt_area_km)
        return np.exp(shift) * self.law.integral(left, self.stop if right is None else right)

    def mapped_core_estimate(self):
        outer = self.table.iloc[0]
        return outer.enclosed_km3 + self.volume(outer.sqrt_area_km)


def select_band(grid, data, *, coverage=None):
    """Apply the repository screen. A bracket fallback is always labelled."""
    if coverage not in (None, 0., .5, .9):
        raise ValueError("Choose bracket, majority or strict coverage")
    if len(np.unique(data.xy, axis=0)) < 6:
        return None
    table, _, _ = rank_table(grid, data)
    screens = (.5, 0.) if coverage is None else (coverage,)
    for fraction in screens:
        selected = select_ranks(table, fraction)
        if not len(selected):
            continue
        band = table.iloc[selected]
        x, z = ordered_ranks(band.sqrt_area_km, band.thickness_cm)
        count, _ = choose_count(x, np.exp(z))
        law = exponential_segments(x, z)[count]
        if law.rates[-1] <= 0:
            return None
        label = {0.: "brackets", .5: "majority", .9: "strict"}[fraction]
        result = Band(label, band, law, np.sqrt(np.pi) * grid.radii[-1])
        with np.errstate(over="ignore", invalid="ignore"):
            v = result.volume()
        return result if np.isfinite(v) and v > 0 else None
    return None


def _ring_shares(total, layers, levels, order=4):
    """Approximate mean fractions per differential area at a total contour.

    Each radial crossing contributes r / |d log T / dr|. Include both sides of
    a detached patch and holes. Use the same angular quadrature as rank_table.
    Normalize interpolated phase thicknesses at each crossing.
    """
    r = total.radii
    z = total.log10_cm
    fields = np.stack([g.log10_cm for g in layers], axis=-1)
    changes = np.roll(fields, -1, axis=1) - fields
    shares = np.zeros((len(levels), len(layers)))
    q, weights = roots_legendre(order)
    for u, w in zip((q+1)/2, weights/2):
        sampled = z + u * (np.roll(z, -1, axis=1) - z)
        for k, t in enumerate(np.log10(levels)):
            i, j = np.where((sampled[:-1] >= t) != (sampled[1:] >= t))
            dz = sampled[i+1, j] - sampled[i, j]
            f = (t - sampled[i, j]) / dz
            dr = r[i+1] - r[i]
            weight = w * (r[i] + f*dr) * dr / np.abs(dz)
            a = fields[i, j] + u*changes[i, j]
            b = fields[i+1, j] + u*changes[i+1, j]
            logs = (a + f[:, None]*(b-a)) * np.log(10.)
            shares[k] += weight @ softmax(logs, axis=1)
    mass = shares.sum(axis=1, keepdims=True)
    if not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError("Unresolved contour crossing")
    return shares / mass


def allocate(band, total, layers):
    """Freeze edge compositions beyond the band. No unsupported footprint enters."""
    rows = band.table.iloc[::-1]
    x = rows.sqrt_area_km.to_numpy()
    cuts = np.r_[0., .5*(x[1:]+x[:-1]), band.stop]
    weights = np.array([band.volume(a, b) for a, b in zip(cuts[:-1], cuts[1:])])
    shares = _ring_shares(total, layers, rows.thickness_cm.to_numpy())
    target = weights @ shares
    if not np.isclose(target.sum(), band.volume(), rtol=1e-8, atol=0):
        raise ValueError("Phase allocations do not recover the total profile")
    return target, shares, weights


def dilate(grid, factor):
    """Scale the chart near the vent, tapering to the same physical Earth rim."""
    r = grid.radii
    edge = r[-1] / 3
    new = factor*r + (1-factor)*np.maximum(r-edge, 0.) * 1.5
    new[-1] = r[-1]
    if not np.all(np.diff(new) > 0):
        raise ValueError("Dilation reverses chart radii")
    return PolarField(new, grid.log10_cm, grid.axis)


@dataclass(frozen=True)
class Match:
    field: PolarField
    original: Band | None
    achieved: Band | None
    status: str
    scale: float


def match(grid, data, band, target):
    """Solve for a radial dilation and independently reselect its supported ranks."""
    def keep(status):
        return Match(grid, band, band, status, 1.)

    if band is None:
        return keep("no phase band")
    if target is None:
        return keep("no total band")
    if not np.isfinite(target) or target <= 0:
        return keep("invalid target")
    if np.isclose(band.volume(), target, rtol=1e-12, atol=0):
        return keep("matched")
    scale, current = 1., band
    for _ in range(4):
        # On a fixed rank set x -> s*x, the volume measure gains a factor s².
        # Truncate the transformed integral at Earth's actual area, even for flat tails.
        def discrepancy(s):
            a = s / scale
            return a*a*current.volume(right=current.stop / a) - target

        if discrepancy(.5) > 0 or discrepancy(2.) < 0:
            return keep("outside scale range")
        scale = brentq(discrepancy, .5, 2., xtol=1e-11)
        candidate = dilate(grid, scale)
        current = select_band(candidate, data)
        if current is None or (band.screen == "majority" and current.screen != "majority"):
            return keep("lost support")
        if np.isclose(current.volume(), target, rtol=1e-5, atol=0):
            return Match(candidate, band, current, "matched", float(scale))
    return keep("unstable ranks")


@dataclass(frozen=True)
class Guidance:
    total: Band | None
    targets: np.ndarray | None
    matches: tuple[Match, ...]
    fractions: np.ndarray | None
    weights: np.ndarray | None

    @property
    def all_matched(self):
        """Numerical feasibility only. Neither spatial fit nor total closure follows."""
        return self.targets is not None and all(m.status == "matched" for m in self.matches)

    def recheck_total(self, study, *, partial_floors=False):
        """Re-screen the physical sum, including unchanged fallback fields.

        An exponential fitted to a sum is not additive over separate
        thickness-area fits. Compare this volume against self.total explicitly.
        """
        if len(study.names) != len(self.matches):
            raise ValueError("Different phase count")
        layers = [m.field for m in self.matches]
        r = np.unique(np.concatenate([g.radii for g in layers]))
        if len(r) % 2 == 0:
            # The every-other-ring refinement test must keep the Earth rim.
            i = np.argmax(np.diff(r))
            r = np.insert(r, i + 1, .5 * (r[i] + r[i+1]))
        aligned = []
        for g in layers:
            z = np.column_stack([np.interp(r, g.radii, col) for col in g.log10_cm.T])
            aligned.append(PolarField(r, z, g.axis))
        total = sum_grid(aligned)
        env, exhaustive = section_background(study)
        return total, select_band(total, env if partial_floors else env.subset(exhaustive))


def guide(study, layers, *, partial_floors=False):
    """Guide a partition using only training readings, keeping shortfalls explicit."""
    if len(layers) != len(study.names):
        raise ValueError("Need a grid per phase")
    first = layers[0]
    if any(g.axis != first.axis or not np.array_equal(g.radii, first.radii)
           or g.log10_cm.shape != first.log10_cm.shape for g in layers):
        raise ValueError("Allocation needs a common grid")
    env, exhaustive = section_background(study)
    total = sum_grid(layers)
    band = select_band(total, env if partial_floors else env.subset(exhaustive))
    targets = fractions = weights = None
    if band is not None:
        targets, fractions, weights = allocate(band, total, layers)
    results = []
    for i, field in enumerate(layers):
        data = study.table.data.subset(study.direct(i))
        original = select_band(field, data)
        target = None if targets is None else targets[i]
        results.append(match(field, data, original, target))
    return Guidance(band, targets, tuple(results), fractions, weights)


def sum_at(layers, xy):
    """Sum physical thickness at common locations after different phase dilations."""
    values = [g.at_xy(*np.asarray(xy).T) for g in layers]
    return np.logaddexp.reduce(np.array(values)*np.log(10.), axis=0) / np.log(10.)


def reconstruct(study, floors=None, *, sharing="adaptive", one_sided=False):
    """Fit the full-data experiment. Inspect every status before using a grid.

    The first result contains all adaptive (or control) fields before
    adjustment. The second contains the guide, targets and individual
    decisions. Omitted phases have no implied zero thickness.
    """
    from .shared import calibrate, fit_background, partition_grid

    background, at_sites = fit_background(study)
    partial = None
    if floors is not None:
        z = background.at_xy(*floors.table.data.xy.T) * np.log(10.)
        partial = floors, z
    model = calibrate(study, at_sites, sharing, partial=partial, one_sided=one_sided)
    layers = partition_grid(background, model)
    return layers, guide(study, layers)
