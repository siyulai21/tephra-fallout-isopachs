"""Conditional phase models sharing a common gap-thinning geometry."""
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from ..core.earth import EarthDomain
from ..core.likelihood import censored_terms, observation_log_event
from ..core.phases import design
from ..core.validation import valid_training
from ..visualization.deposit_field import PolarField, polar_nodes
from . import joint
from .wrapped_angular import gap_thinning


def section_background(study):
    """One aggregate per physical section for the initial geometry only.

    A partial non-overlapping sum gives a floor. A lone upper bound on a
    subset cannot bound a whole bed. Never combine different sections.
    The flag distinguishes exhaustive sums from derived partial floors.
    """
    d = study.table.data
    if np.any(d.log_sd):
        raise ValueError("Aggregation needs an explicit error model for uncertain sections")
    groups = defaultdict(list)
    for i, reading in enumerate(study.table.readings):
        groups[reading.section].append(i)
    starts, bounds, complete = [], [], []
    for rows in groups.values():
        indices = set()
        for i in rows:
            indices.update(set.intersection(*map(set, study.operators[i])))
        whole = len(indices) == len(study.names)
        sub = d.subset(rows)
        low = np.where(sub.censored & ~sub.interval, 0., np.exp(sub.log_value)).sum()
        high = np.exp(np.where(sub.interval, sub.interval_log_upper, sub.log_value)).sum()
        floor = not whole or sub.reported_minimum.any()
        if floor and low == 0:
            continue
        starts.append(rows[0])
        complete.append(whole)
        bounds.append((low, high, floor))
    result = d.subset(np.asarray(starts, dtype=int))
    for i, (lo, hi, floor) in enumerate(bounds):
        interval = not floor and 0 < lo < hi
        result.log_value[i] = np.log(lo or hi)
        result.reported_minimum[i] = floor
        result.censored[i] = interval or lo == 0
        result.lower_censored[i] = interval
        result.interval_log_upper[i] = np.log(hi) if interval else np.nan
    return result, np.asarray(complete, bool)


@dataclass(frozen=True)
class Geometry:
    """Smooth strength of phase-specific deviations from a common geometry."""

    earth: EarthDomain
    length: float
    support: tuple
    sharing: str

    @classmethod
    def from_training(cls, study, sharing):
        if sharing not in ("common", "fixed", "adaptive"):
            raise ValueError("Choose common, fixed or adaptive sharing")
        earth = EarthDomain.wgs84(study.table.vent[1])
        d = study.table.data
        distances = earth.rho(np.unique(d.xy, axis=0))
        if not np.any(distances > 0):
            raise ValueError("Need off-vent evidence")
        length = float(np.median(distances[distances > 0]))
        support = []
        for i in range(len(study.names)):
            locations = np.unique(d.xy[study.direct(i)], axis=0)
            support.append(np.log1p(earth.rho(locations) / length))
        return cls(earth, length, tuple(support), sharing)

    def freedom(self, radii):
        """Local effective counts at each radius, counting a location at most once."""
        u = np.log1p(np.asarray(radii) / self.length)
        result = np.zeros((len(u), len(self.support)))
        if self.sharing == "common":
            return result
        for j, points in enumerate(self.support):
            n = len(points)
            if n and self.sharing == "adaptive":
                n = np.exp(-.5 * ((u[:, None] - points) / .7)**2).sum(axis=1)
            result[:, j] = n / (8. + n)
        return result

    def features(self, xy):
        norm = np.array([1 / self.earth.axis_scale, self.earth.axis_scale])
        x = np.asarray(xy) * norm / self.length
        m = (x*x).sum(axis=1)
        inner = 1 / (1 + m)
        tilt = x * (np.sqrt(inner) * (1 - m * (self.length / self.earth.rho_max)**2))[:, None]
        radial = np.tanh(.5 * np.log((1 + m) / 2))
        common = np.column_stack((np.ones(len(x)), inner, radial, tilt))
        # A phase may turn between near and far. Both angular terms vanish at the vent.
        direction = np.column_stack((tilt, tilt * radial[:, None]))
        r, inverse = np.unique(np.sqrt(m), return_inverse=True)
        strength = self.freedom(r * self.length)[inverse]
        return common, direction, strength


@dataclass(frozen=True)
class Partition:
    geometry: Geometry
    correction: np.ndarray
    fractions: np.ndarray

    def phase_logs(self, base, xy):
        common, direction, strength = self.geometry.features(xy)
        total, log_share = _predict(self.correction, self.fractions, common, direction,
                                    strength, np.asarray(base))
        return total[:, None] + log_share


def _predict(c, b, common, direction, strength, base):
    total = base + common @ c
    logits = b[0] + common[:, 2, None] * b[1] + strength * (direction @ b[2:])
    return total, logits - logsumexp(logits, axis=1, keepdims=True)


def prepare(table, names, *, whole_sections=(), partial_sections=()):
    """Resolve explicitly reviewed sections without changing the source readings.

    Accept a lone cumulative ALL despite uncertain phase attribution only when
    the caller confirms its eruption and extent. Put known partial packages
    (including undifferentiated ones) in partial_sections before assuming
    any standalone undifferentiated totals. Returns the main design and
    optional extra floors, for use after a training-only split.
    """
    whole, partial = set(whole_sections), set(partial_sections)
    if whole & partial:
        raise ValueError("A section cannot be both complete and partial")
    main = table.select([r.section not in partial for r in table.readings])
    if whole:
        rows = [r for r in main.readings if r.section in whole]
        if (len(rows) != len(whole) or {r.section for r in rows} != whole
                or any(r.scope != "cumulative_all" or r.phases != "ALL" for r in rows)):
            raise ValueError("Require one cumulative ALL per reviewed whole section")
        # Only the operator changes. Preserve the attribution and the reported
        # measurement, lower bound, upper bound or interval for the audit.
        lookup = {r.evidence: r for r in rows}
        main = replace(main, readings=tuple(
            replace(r, attribution="certain") if r.section in whole else r for r in main.readings))
    study = design(main, names)
    if whole:
        original = tuple(lookup.get(r.evidence, r) for r in study.table.readings)
        study = replace(study, table=replace(study.table, readings=original))
    return study, partial_evidence(study, table, partial) if partial else None


def partial_evidence(study, source, sections):
    """Recover audited positive components from otherwise unused sections.

    Each named section needs a source check for primary, non-overlapping
    material belonging to the target. Its summed lower endpoints constrain
    the total once. Do not promote an upper limit, assign a phase, replace an
    explicit alternative, or add a second reading to an already used section.
    """
    sections = set(sections)
    if not sections or source.vent != study.table.vent:
        raise ValueError("Specify partial sections from the same eruption")
    part = source.select([r.section in sections for r in source.readings])
    if any(r.scope in ("cumulative_all", "undifferentiated_distal") for r in part.readings):
        raise ValueError("Keep whole-bed readings in the primary design")
    floors = design(part, study.names, minimum_sections=sections)
    _check_floors(study, floors)
    return floors


def _check_floors(study, floors):
    ids = {e for group in study.evidence for e in group}
    sections = {r.section for r in study.table.readings}
    if (floors.names != study.names or floors.table.vent != study.table.vent
            or not floors.table.data.reported_minimum.all()
            or any(op != (tuple(range(len(study.names))),) for op in floors.operators)
            or any(r.section in sections for r in floors.table.readings)
            or any(e in ids for group in floors.evidence for e in group)):
        raise ValueError("Require non-overlapping partial sections of the same target")


def _base(study, values):
    values = np.asarray(values)
    if values.shape != (len(study.operators),) or not np.isfinite(values).all():
        raise ValueError("Need a finite background log thickness for each training row")
    return values


def _objective(study, geometry, base, partial=None, one_sided=False):
    """One log likelihood per reading, averaging alternative subset events."""
    d = study.table.data
    features = geometry.features(d.xy)
    if partial is not None:
        floors, background = partial
        _check_floors(study, floors)
        observed = floors.table.data
        offset = _base(floors, background)
        linear = geometry.features(observed.xy)[0]
    counts = np.array([len(op) for op in study.operators])
    idx = np.repeat(np.arange(len(d.xy)), counts)
    starts = np.cumsum(counts) - counts
    sub = d.subset(idx)
    sd = np.hypot(np.log(2.), sub.log_sd)
    k = len(study.names)
    mask = np.full((len(idx), k), -np.inf)
    for i, group in enumerate(g for op in study.operators for g in op):
        mask[i, list(group)] = 0.
    # Unit regularization on scaled parameters. Base already captures shared thinning.
    scales = np.r_[[.7, 1., .7, .6, .6], np.repeat([2., 1., 2., 2., 1., 1.], k)]

    def decode(v):
        scaled = v * scales
        return Partition(geometry, scaled[:5], scaled[5:].reshape(6, k))

    def objective(v):
        p = decode(v)
        z, share = _predict(p.correction, p.fractions, *features, base)
        pieces = share[idx] + mask
        sums = logsumexp(pieces, axis=1)
        mu = z[idx] + sums
        likelihood = observation_log_event(sub, mu, sd)
        normalizer = np.logaddexp.reduceat(likelihood, starts)
        loss = .5 * (v @ v) - np.sum(normalizer - np.log(counts))
        derivative = (mu - sub.log_value) / sd**2
        m = sub.censored
        if np.any(m):
            derivative[m] = censored_terms(mu[m], sub.log_value[m], sd[m],
                                           sub.lower_censored[m], sub.interval_log_upper[m])[1]
        derivative *= np.exp(likelihood - normalizer[idx])
        delta = derivative[:, None] * (np.exp(pieces - sums[:, None]) - np.exp(share[idx]))
        dz = np.add.reduceat(derivative, starts)
        dq = np.add.reduceat(delta, starts, axis=0)
        common, direction, strength = features
        gradient = np.vstack((dq.sum(axis=0), common[:, 2] @ dq, direction.T @ (strength*dq)))
        dc = common.T @ dz
        if partial is not None:
            # An unidentified component only informs total thickness. Keeping
            # this term separate also freezes the scale of the control geometry.
            predicted = offset + linear @ p.correction
            if one_sided:
                nll, slope, _ = censored_terms(predicted, observed.log_value, np.log(2.), True)
            else:
                residual = (predicted - observed.log_value) / np.log(2.)
                nll, slope = .5 * residual**2, residual / np.log(2.)
            loss += nll.sum()
            dc += linear.T @ slope
        return loss, v + scales * np.r_[dc, gradient.ravel()]

    return objective, decode, np.zeros_like(scales)


def calibrate(study, base_log_cm, sharing="adaptive", *, partial=None, one_sided=False):
    """Calibrate a training-site partition from the initial section map.

    Optional partial=(partial_evidence(...), background_log_cm) contains
    additional training sections only. Fit derived minima at their thresholds
    by default. one_sided tests a survival likelihood for these derived floors
    only, leaving the source likelihoods unchanged. Exclude test sections
    and their locations from both inputs before calibrating.
    """
    geometry = Geometry.from_training(study, sharing)
    base = _base(study, base_log_cm)
    if one_sided and partial is None:
        raise ValueError("One-sided sensitivity requires partial sections")
    if len(study.names) == 1 and partial is None:
        return Partition(geometry, np.zeros(5), np.zeros((6, 1)))
    fun, decode, seed = _objective(study, geometry, base, partial, one_sided)
    fit = minimize(fun, seed, method="L-BFGS-B", jac=True,
                   options={"ftol": 1e-11, "maxiter": 500, "maxls": 50})
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError(f"Phase calibration failed: {fit.message}")
    return decode(fit.x)


def partition_grid(background, partition):
    """Evaluate all phases on one Earth mesh. Fields are in log10 cm."""
    r, a = background.radii, background.angles
    xy = np.column_stack(((np.outer(r, np.sin(a)) * background.axis).ravel(),
                          (np.outer(r, np.cos(a)) / background.axis).ravel()))
    z = partition.phase_logs(background.log10_cm.ravel() * np.log(10.), xy)
    layers = z.T.reshape(-1, len(r), len(a)) / np.log(10.)
    return [PolarField(r, layer, background.axis) for layer in layers]


def fit_background(study, n_radii=193, n_angles=240):
    """Return a gap-thinning map and training predictions for sharing comparisons."""
    env, _ = section_background(study)
    if not valid_training(env):
        raise ValueError("Insufficient section support for a shared field")
    lat = study.table.vent[1]
    fit = gap_thinning.fit(env.canonical(), lat)
    joint._compact(fit)
    r, xy, axis = polar_nodes(study.table.data, lat, n_radii, n_angles)
    pts = np.vstack((np.zeros((1, 2)), xy))
    z = np.concatenate([joint._median(fit, pts[i:i+160]) for i in range(0, len(pts), 160)])
    values = np.r_[np.repeat(z[0], n_angles), z[1:]].reshape(n_radii, n_angles)
    return PolarField(r, values / np.log(10.), axis), joint._median(fit, study.table.data.xy)


def reconstruct(study, floors=None, *, sharing="adaptive", one_sided=False):
    """Return one conditional field per declared unit on a common Earth grid."""
    background, at_sites = fit_background(study)
    partial = None
    if floors is not None:
        z = background.at_xy(*floors.table.data.xy.T) * np.log(10.)
        partial = floors, z
    model = calibrate(study, at_sites, sharing, partial=partial, one_sided=one_sided)
    return partition_grid(background, model)
