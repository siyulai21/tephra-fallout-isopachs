"""Partition a fixed whole-deposit field without changing total thickness."""
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp, roots_legendre

from ..core.earth import EarthDomain
from ..core.likelihood import censored_terms, observation_log_event
from ..visualization.deposit_field import PolarField


@dataclass(frozen=True)
class Allocation:
    """Positive shares on a common total, including within-cell integration."""

    names: tuple[str, ...]
    earth: EarthDomain

    def phase_logs(self, xy, total):
        """Add shares after evaluating the fixed field, including off the mesh."""
        return self.log_shares(xy, total) + np.asarray(total)[:, None]

    def _check(self, field):
        if not (np.isclose(field.axis, self.earth.axis_scale, rtol=1e-12, atol=0.)
                and np.isclose(field.radii[-1], self.earth.rho_max, rtol=1e-12, atol=0.)
                and field.radii[0] == 0. and np.all(np.diff(field.radii) > 0.)
                and np.isfinite(field.log10_cm).all()):
            raise ValueError("The fixed field must use the same Earth chart")

    def grids(self, field):
        """Sample diagnostic contours. Interpolate the total first for predictions."""
        self._check(field)
        r = field.radii[:, None]
        xy = _coordinates(field, r, field.angles)
        z = self.phase_logs(xy, field.log10_cm.ravel() * np.log(10.))
        return [PolarField(field.radii, layer.reshape(field.log10_cm.shape) / np.log(10.), field.axis)
                for layer in z.T]

    def volumes(self, field, order=4):
        """Bulk km³ on the fixed field's common within-cell quadrature."""
        self._check(field)
        r, z = field.radii, field.log10_cm
        dr = np.diff(r)[:, None]
        delta = np.roll(z, -1, axis=1) - z
        offsets, weights = roots_legendre(order)
        rule = list(zip((offsets+1.)/2., weights/2.))
        step = 2.*np.pi / z.shape[1]
        result = np.zeros(len(self.names))
        for az, wa in rule:
            angles = field.angles + az*step
            plane = z + az*delta
            dz = np.diff(plane, axis=0)
            for u, wr in rule:
                rho = r[:-1, None] + u*dr
                total = (plane[:-1] + u*dz).ravel() * np.log(10.)
                shares = np.exp(self.log_shares(_coordinates(field, rho, angles), total))
                volume = (rho*dr).ravel().repeat(len(angles)) * np.exp(total)
                result += wa*wr * (volume @ shares)
        return result * (1e-5 * step)


@dataclass(frozen=True)
class Fractions(Allocation):
    """Conditional estimates in the equal-area chart. Log thickness is in natural log cm."""

    centre: float
    radius: float
    coefficients: np.ndarray
    anchor: float | None = None
    tail: tuple[int, float, float] | None = None
    opening: object | None = None
    proximal_km: float | None = None

    def _features(self, xy, total):
        # Bounded slope against log thickness. Pure profile fields preserve the
        # entire level-set family, even outside the measured thickness range.
        profile = 4. * np.tanh((total - self.centre) / 4.)
        axis = self.earth.axis_scale
        planar = xy * [1 / axis, axis]
        r2 = np.sum(planar**2, axis=1)
        scale = (1. - r2 / self.earth.rho_max**2) / np.sqrt(self.radius**2 + r2)
        # Cubic onset prevents a new first derivative at the vent.
        scale *= r2 / (r2 + .25 * self.radius**2)
        if self.anchor is not None:
            # Flatten the tilt both at the vent and above the training maximum.
            # Its derivative in log thickness is bounded by sqrt(3)/8.
            deficit = np.maximum(self.anchor - total, 0.)
            scale *= deficit**2 / (9. + deficit**2)
        features = np.column_stack((np.ones(len(total)), profile, planar * scale[:, None]))
        if self.opening is not None:
            kernels = self.opening.kernels(xy, self.earth)
            features = np.column_stack((features, logsumexp(kernels, axis=1)))
        if self.proximal_km is not None:
            # A near-source contrast is local. Its logit contribution has
            # zero gradient at the vent and decays as inverse distance squared.
            features = np.column_stack((features, 1. / (1. + r2 / self.proximal_km**2)))
        return features

    def log_shares(self, xy, total):
        xy, total = np.asarray(xy, float), np.asarray(total, float)
        if (total.ndim != 1 or xy.shape != (len(total), 2)
                or not np.isfinite(total).all() or not np.isfinite(xy).all()):
            raise ValueError("Supply a finite log total for each coordinate")
        if np.any(self.earth.rho(xy) > self.earth.rho_max * (1. + 1e-12)):
            raise ValueError("Location outside the equal-area Earth chart")
        if self.tail is None:
            logits = self._features(xy, total) @ self.coefficients
        else:
            # Two continuations can have identical likelihood. Compress the
            # unobserved decline and assign the rest to a ghost logit. The
            # logit slope differences remain convex combinations of slopes.
            column, threshold, slope = self.tail
            d = np.maximum(threshold - total, 0.)
            shift = d + .25 * np.expm1(-4. * d)
            logits = self._features(xy, total + shift) @ self.coefficients
            logits[:, column] += slope * shift
        return log_softmax(logits, axis=1)


def _coordinates(field, rho, angles):
    return np.column_stack(((rho * np.sin(angles) * field.axis).ravel(),
                            (rho * np.cos(angles) / field.axis).ravel()))


def _objective(data, operators, total, features, start, scales):
    """Marginalize each competing assignment once in the original log-cm likelihood."""
    counts = np.array(list(map(len, operators)))
    idx = np.repeat(np.arange(len(total)), counts)
    first = np.cumsum(counts) - counts
    mask = np.full((len(idx), start.shape[1]), -np.inf)
    for j, group in enumerate(g for op in operators for g in op):
        mask[j, list(group)] = 0.
    obs = data.subset(idx)
    sd = np.hypot(np.log(2.), obs.log_sd)
    # Repeated reports of the same package at a proxy share weight. Different
    # units at the same coordinates are distinct evidence, never a section sum.
    keys = [(tuple(x), tuple(sorted(op))) for x, op in zip(data.xy, operators, strict=True)]
    repeats = Counter(keys)
    weight = np.array([1. / repeats[key] for key in keys])

    def decode(v):
        return start + v.reshape(start.shape)*scales

    def objective(v):
        logp = log_softmax(features @ decode(v), axis=1)
        parts = logp[idx] + mask
        q = logsumexp(parts, axis=1)
        mu = total[idx] + q
        events = observation_log_event(obs, mu, sd)
        norm = np.logaddexp.reduceat(events, first)
        loss = .5 * (v @ v) - weight @ (norm - np.log(counts))
        d = (mu - obs.log_value) / sd**2
        m = obs.censored
        if m.any():
            d[m] = censored_terms(mu[m], obs.log_value[m], sd[m], obs.lower_censored[m],
                                  obs.interval_log_upper[m])[1]
        d *= np.exp(events - norm[idx]) * weight[idx]
        dp = d[:, None] * (np.exp(parts - q[:, None]) - np.exp(logp[idx]))
        gradient = features.T @ np.add.reduceat(dp, first, axis=0)
        return loss, v + (gradient * scales).ravel()

    return objective, decode


def fit(study, log_total_cm, *, mode="anchored", ghost=None, prior=.1, tail_slope=None,
        sections=None, opening=None, proximal=False):
    """Estimate shares conditional on the given total at the training coordinates.

    Supply a design whose ALL rows cover every named phase, including any
    declared missing phase. A ghost has no direct readings. Its prior is the
    reference fraction at the centre. It supplies no thickness observation.
    The profile option preserves all level sets. Directional allows a broad
    azimuthal contrast. The default anchored mode delays that contrast to
    preserve the peak.
    For a sensitivity test set tail_slope to ±0.9. Only totals thinner
    than any fraction-bearing training point get different allocations.
    Supply the original section reduction to learn composition against
    measured local totals where available, even with unnamed components.
    Set proximal to let near-vent phase proportions depart from the regional
    relationship where measurements span both distance scales.
    """
    if tail_slope is not None and (ghost is None or not -.9 <= tail_slope <= .9):
        raise ValueError("A tail scenario needs a declared ghost and slope in [-0.9, 0.9]")
    k = len(study.names)
    values = np.asarray(log_total_cm, float)
    if values.shape != (len(study.operators),) or not np.isfinite(values).all():
        raise ValueError("Supply one finite log total per design row")
    if mode not in ("constant", "profile", "directional", "anchored"):
        raise ValueError("Choose constant, profile, directional or anchored")
    if opening is not None and (mode != "anchored" or k < 2 or ghost is not None):
        raise ValueError("Paired lobes require an anchored multi-unit design without a ghost prior")
    start = np.zeros((4 + int(opening is not None), k))
    if ghost is not None:
        if ghost not in study.names or k < 2 or not 0. < prior < 1.:
            raise ValueError("Specify a missing phase and a prior strictly between zero and one")
        j = study.names.index(ghost)
        if study.direct(j).any():
            raise ValueError("A ghost cannot have direct measurements")
        start[0, j] = np.log(prior * (k-1) / (1. - prior))
    earth = EarthDomain.wgs84(study.table.vent[1])
    if k == 1:
        return Fractions(study.names, earth, 0., 1., start)
    # At fixed thickness the likelihood of a whole-bed observation is
    # constant in all fraction parameters. Exclude it also from scale selection.
    keep = np.array([op != (tuple(range(k)),) for op in study.operators], bool)
    if not keep.any():
        raise ValueError("A total alone carries no information about phase fractions")
    data = study.table.data.subset(keep)
    operators = [study.operators[i] for i in np.flatnonzero(keep)]
    total = values[keep]
    pts, ids, inverse = np.unique(data.xy, axis=0, return_index=True, return_inverse=True)
    if not np.allclose(total[ids][inverse.ravel()], total, atol=1e-10, rtol=0.):
        raise ValueError("The same location must have a single fixed total")
    r = earth.rho(pts)
    length = np.median(r[r > 0]) if (r > 0).any() else 1.
    local = None
    if proximal:
        from .wrapped_angular.reach import CORE_KM

        if mode != "anchored":
            raise ValueError("Proximal offsets require anchored shares")
        transition = 4 * CORE_KM
        if np.count_nonzero(r <= transition) >= 3 and np.count_nonzero(r >= 2*transition) >= 3:
            local = transition
            start = np.vstack((start, np.zeros(k)))
    anchor = float(total.max()) if mode == "anchored" else None
    model = Fractions(study.names, earth, float(np.median(total[ids])), float(length), start,
                      anchor, opening=opening, proximal_km=local)
    features = model._features(data.xy, total)
    direct = np.array([len(np.unique(data.xy[study.direct(i)[keep]], axis=0)) for i in range(k)])
    scales = np.zeros_like(start)
    scales[0] = 2.
    if mode != "constant":
        scales[1] = .35
    if mode in ("directional", "anchored"):
        scales[2:4] = .8 * direct / (direct + 8.)
    slope = .25 if mode == "anchored" else .4
    caps = [np.inf, slope, .75, .75]
    if opening is not None:
        # Only the pooled unit has an extra contrast. No separate
        # coefficients can be learned from data on its sum alone.
        scales[4, opening.column] = 1.
        caps.append(3.)
    if local is not None:
        # One pooled, regularised departure per directly observed unit.
        # Do not give an unobserved phase its own near-vent anomaly.
        scales[-1] = .5 * direct / (direct + 8.)
        caps.append(np.log(2.))
    limits = np.broadcast_to(np.array(caps)[:, None], scales.shape)
    bounds = np.divide(limits, scales, out=np.zeros_like(scales), where=scales > 0).ravel()
    lower = -bounds
    if opening is not None:
        lower[4*k:5*k] = 0.
    # A complete 10 + 5 cm log supplies proportions 10/15 and 5/15 even
    # where the regional median is 20. Use the predicted field for the
    # spatial features. The measured denominator only enters the response.
    response_scale = total
    if sections is not None:
        observed = sections.exact_totals()
        response_scale = np.array([observed.get(study.table.readings[i].section, values[i])
                                   for i in np.flatnonzero(keep)])
    fun, decode = _objective(data, operators, response_scale, features, start, scales)
    result = minimize(fun, np.zeros(start.size), jac=True, method="L-BFGS-B",
                      bounds=list(zip(lower, bounds)), options={"maxiter": 500, "ftol": 1e-11})
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f"Fraction calibration failed: {result.message}")
    tail = None if tail_slope is None else (j, float(total.min()), tail_slope)
    return Fractions(study.names, earth, model.centre, model.radius, decode(result.x), anchor, tail, opening, local)


def _phase_screen(report, n):
    """Distinguish geometry to inspect from structure with no local witness."""
    screen = report["geological_screen"]
    highs, lows, sharp = [], [], []
    for row in report["contours"]:
        f = row["footprint"]
        if f["status"] != "resolved":
            continue
        if any(not patch["at_least_level_rows"] for patch in f["detached"]):
            highs.append(row["level_cm"])
        if any(not pocket["below_level_rows"] for pocket in f["pockets"]):
            lows.append(row["level_cm"])
        if any(loop["by_scale"]["2pct"]["inward_45"] for loop in row["loop_metrics"]):
            sharp.append(row["level_cm"])
    # Wind changes can produce real bends. Flag their levels without deleting
    # contours, modifying the fit, or labelling an empty survey sector upwind.
    screen.update(unwitnessed_highs_cm=highs, unwitnessed_lows_cm=lows,
                  inspect_sharp_turns_cm=sharp)
    if n < 3:
        screen.update(disposition="withhold", reason="Fewer than three direct locations")
    elif highs or lows:
        screen.update(disposition="withhold", reason="Unwitnessed detached high or enclosed low")


def reconstruct(study, field, *, mode="anchored", ghost=None, prior=.1, tail_slope=None):
    """Partition a compatible whole-sequence grid and screen every phase.

    The caller must verify vent, coordinates, provenance and deposit scope.
    The screens are diagnostics. Always inspect the maps at all three scales.
    """
    total = field.at_xy(*study.table.data.xy.T) * np.log(10.)
    model = fit(study, total, mode=mode, ghost=ghost, prior=prior, tail_slope=tail_slope)
    return model, diagnostics(study, field, model)


def diagnostics(study, field, model):
    """Screen each component. A pooled measurement cannot witness either lobe."""
    from . import joint_review, lobes, review

    data = study.table.data
    total = field.at_xy(*data.xy.T) * np.log(10.)
    grids = model.grids(field)
    volumes = model.volumes(field)
    phases = {}
    paired = isinstance(model, lobes.Branches)
    if (model.pooled.names if paired else model.names) != study.names:
        raise ValueError("The fitted partition and observation names must agree")
    outputs = list(zip(model.names, grids, volumes, strict=True))
    if paired:
        j = model.pooled.opening.column
        outputs.append((study.names[j], joint_review.sum_grid(grids[j:j+2]), volumes[j:j+2].sum()))
    for name, grid, volume in outputs:
        mask = (study.direct(study.names.index(name)) if name in study.names
                else np.zeros(len(data.xy), dtype=bool))
        direct = data.subset(mask)
        levels = joint_review.levels(grid)
        peak_log10 = grid.log10_cm.max()
        if peak_log10 < -1.:
            # An empty 0.1 cm plate cannot reveal irregularities in a trace.
            decade = 10.**np.floor(peak_log10)
            if decade > 0.:
                levels = np.r_[decade * np.array([1., 2.5, 5.]), levels]
        report = review.support(grid, direct, {}, levels)
        n = len(np.unique(direct.xy, axis=0))
        _phase_screen(report, n)
        phases[name] = dict(direct_locations=n, conditional_km3=float(volume), **report)

    # Only disjoint beds in one audited section can form a lower-end sum.
    # A positive discrepancy is a tension with the supplied median. It does
    # not imply that an uncertain observed thickness is a hard physical bound.
    sections = defaultdict(list)
    for i, reading in enumerate(study.table.readings):
        if not data.censored[i] or data.interval[i]:
            sections[reading.section].append(i)
    excess = []
    for section, rows in sections.items():
        low = logsumexp(data.log_value[rows])
        z = total[rows[0]]
        if low > z + 1.e-10:
            excess.append(dict(section=section, lower_sum_cm=float(np.exp(low)),
                               fixed_cm=float(np.exp(z)), evidence=[study.evidence[i] for i in rows]))
    result = dict(phases=phases, section_excess=excess, unresolved=study.unresolved,
                  assumed_totals=study.assumed_totals)
    if paired:
        # Never count the pooled volume twice.
        parent = study.names[j]
        result["recombined"] = {parent: phases.pop(parent)}
    return result
