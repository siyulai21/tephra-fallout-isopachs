"""Conditional joint reconstruction of positive phase fields on a common Earth."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from ..core.likelihood import normal_log_event
from ..core.phases import Design
from ..core.validation import valid_training
from .latent import CloudPrior, LatentFall
from .wrapped_angular import crosswind, gap_thinning, parsimonious
from .wrapped_angular.reach import ProtectedReach
from .wrapped_angular.regional import Posterior
from .wrapped_angular.trend import TransportTrend


_LOG2 = np.log(2.)


def base_method(use_crosswind, regional):
    """Select the fitter and its receipt name together."""
    if use_crosswind and regional:
        raise ValueError("Choose one flank prior")
    if regional:
        return parsimonious
    return crosswind if use_crosswind else gap_thinning


def _compact(base):
    """Discard dense coefficient matrices before fitting the next phase."""
    if isinstance(base, crosswind.Crosswind):
        _compact(base.base)
    elif isinstance(base, Posterior):
        base.compact_for_prediction()
    elif isinstance(base, gap_thinning.GapThinning):
        _compact(base.current)
        _compact(base.control)
    elif isinstance(base, (TransportTrend, ProtectedReach)):
        _compact(base.original)
        _compact(base.narrow)


def _median(base, xy):
    if hasattr(base, "median"):
        return base.median(xy)
    return base.distribution(xy).quantile(.5)


def transform(z, pivot, coefficients):
    """Strictly increasing in each log thickness, with derivative in [0.5, 1.5]."""
    a, b = coefficients.T
    return z + a + b * np.tanh((pivot - z) / 2.)


@dataclass(frozen=True)
class Calibration:
    coefficients: np.ndarray
    probabilities: tuple[np.ndarray, ...]
    loss: float
    latent: LatentFall | None = None

    def phase_logs(self, base, pivot, xy):
        known = transform(base, pivot, self.coefficients)
        if self.latent is None:
            return known
        return np.column_stack((known, self.latent.log_cm(xy)))


def calibrate(base_log_cm, pivot, observations, operators, *, latent_power=None):
    """One event per residual reading. Alternative sums compete within that event.

    Inputs are the n x k direct-fit predictions at the n remaining sites, the k
    reference thicknesses (both in natural log cm), and the remaining evidence.
    The model discrepancy is a working scale for log thickness, not a site error.
    """
    n, k = base_log_cm.shape
    prior = (None if latent_power is None else
             CloudPrior.from_training(observations, operators, k, latent_power))
    if n == 0:
        return Calibration(np.zeros((k, 2)), (), 0.)
    counts = np.array(list(map(len, operators)))
    indices = np.repeat(np.arange(n), counts)
    starts = np.cumsum(counts) - counts
    mask = np.full((len(indices), k + int(prior is not None)), -np.inf)
    for i, group in enumerate(g for op in operators for g in op):
        mask[i, list(group)] = 0.
    obs = observations.subset(indices)
    sigma = np.hypot(_LOG2, obs.log_sd)

    def scores(params):
        log_cm = transform(base_log_cm, pivot, params[:2*k].reshape(k, 2))
        if prior is not None:
            auxiliary = prior.decode(params[-4:]).log_cm(observations.xy)
            log_cm = np.column_stack((log_cm, auxiliary))
        means = logsumexp(log_cm[indices] + mask, axis=1)
        return normal_log_event(obs.log_value, means, sigma, obs.censored,
                                obs.lower_censored, obs.interval_log_upper)

    def loss(params):
        terms = np.logaddexp.reduceat(scores(params), starts) - np.log(counts)
        penalty = params[:2*k].reshape(k, 2) / [_LOG2 / 2., _LOG2]
        extra = 0. if prior is None else prior.penalty(params[-4:])
        return .5 * np.sum(penalty**2) + extra - terms.sum()

    # A mixture or a large sum residual can have competing allocations. Include
    # one start favouring each contributing phase. This is a local MAP search.
    seeds = [np.zeros((k, 2))]
    for j in np.unique(np.where(np.isfinite(mask[:, :k]))[1]):
        seed = seeds[0].copy()
        seed[j, 0] = _LOG2
        seeds.append(seed)
    bounds = [(-_LOG2, _LOG2), (-1., 1.)] * k
    if prior is not None:
        bounds.extend(prior.bounds)
        seeds = [np.r_[s.ravel(), 0., 0., 0., 0.] for s in seeds]
        for strength, stretch in [(-4., 0.), (1., -.8), (1., .7)]:
            seeds.append(np.r_[np.zeros(2*k), strength, stretch, 0., 0.])
    results = [minimize(loss, s.ravel(), method="L-BFGS-B", bounds=bounds) for s in seeds]
    good = [r for r in results if r.success and np.isfinite(r.fun)]
    if not good:
        raise RuntimeError(f"Phase calibration failed: {results[0].message}")
    best = min(good, key=lambda r: r.fun)
    cloud = None
    if prior is not None:
        cloud = prior.decode(best.x[-4:])
        # When the missing phase has no exclusive reading, allow exactly zero
        # by comparing the nested model with the extra field removed.
        null = [tuple(tuple(j for j in group if j != k) for group in op) for op in operators]
        if all(all(op) for op in null):
            control = calibrate(base_log_cm, pivot, observations, null)
            if best.fun >= control.loss - 1.e-6:
                raise ValueError("No positive latent contribution supported over the zero field")
    logp = scores(best.x)
    weights = np.exp(logp - np.logaddexp.reduceat(logp, starts)[indices])
    return Calibration(best.x[:2*k].reshape(k, 2), tuple(np.split(weights, starts[1:])),
                       float(best.fun), cloud)


@dataclass(frozen=True)
class JointField:
    design: Design
    bases: tuple
    pivot: np.ndarray
    calibration: Calibration
    coupled_rows: np.ndarray

    def phase_logs(self, xy, *, independent=False):
        """Evaluate at WGS84 LAEA points in km, in design.names order.

        With independent=True return only the uncalibrated, directly mapped fields.
        """
        xy = np.asarray(xy, float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError("Expected finite xy in km with shape (n, 2)")
        result = np.empty((len(xy), len(self.bases)))
        for i in range(0, len(xy), 256):
            points = xy[i:i + 256]
            result[i:i + 256] = np.column_stack([_median(b, points) for b in self.bases])
        if independent:
            return result
        return self.calibration.phase_logs(result, self.pivot, xy)

    def calibration_rank(self):
        """Local rank of log sums with fixed assignments, excluding mixtures and priors."""
        fixed = [i for i in self.coupled_rows if len(self.design.operators[i]) == 1]
        if not fixed:
            return 0
        xy = self.design.table.data.xy[fixed]
        base = self.phase_logs(xy, independent=True)
        logs = self.calibration.phase_logs(base, self.pivot, xy)
        jac = np.zeros_like(logs)
        for row, i in enumerate(fixed):
            idx = list(self.design.operators[i][0])
            values = logs[row, idx]
            jac[row, idx] = np.exp(values - logsumexp(values))
        known = jac[:, :len(self.bases)]
        matrix = np.c_[known, known*np.tanh((self.pivot - base)/2.)]
        if self.calibration.latent is not None:
            matrix = np.c_[matrix, jac[:, -1:]*self.calibration.latent.jacobian(xy)]
        return int(np.linalg.matrix_rank(matrix))

    def total_cm(self, xy):
        return np.exp(self.phase_logs(xy)).sum(axis=1)


@dataclass(frozen=True)
class Partition:
    """Joint prediction when a sequence field supplies the spatial support."""
    design: Design
    sequence: object
    fractions: object
    unsupported: tuple[str, ...]
    ghost: str | None
    forced: bool

    def phase_logs(self, xy, *, independent=False):
        if independent:
            raise ValueError("A shared field has no independent phase fits")
        xy = np.asarray(xy, float)
        return self.fractions.phase_logs(xy, _sequence_logs(self.sequence, xy))

    def total_cm(self, xy):
        return np.exp(_sequence_logs(self.sequence, xy))


def _sequence_logs(sequence, xy):
    # A grid stores log10 cm. During validation a fitted model can instead
    # evaluate the training-only log median directly, avoiding interpolation.
    xy = np.asarray(xy, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Expected finite xy in km with shape (n, 2)")
    if hasattr(sequence, "at_xy"):
        return sequence.at_xy(*xy.T) * np.log(10.)
    return _median(sequence, xy)


def fit(design: Design, *, latent_power=None, sequence=None, fixed_total=False, ghost=None,
        use_crosswind=False, sections=None, split_lobes=None, regional=False, proximal=False):
    """Condition on named phases, then update their scales and thinning jointly.

    A direct reading enters only its own gap-thinning fit. No allocation of
    measured totals is passed to a phase as synthetic evidence.

    Supply a compatible whole-sequence PolarField or fitted log-median model
    to handle sparse phases. This only replaces the direct-support refusal.
    Set fixed_total to require the same sequence even with rich direct data.
    For a validation fold the sequence must be learned on training sites only.
    Regional thinning applies to new fields or the two branches of a
    split on a supplied sequence. Proximal offsets affect shares only.
    """
    method = base_method(use_crosswind, regional)
    if regional and sequence is not None and split_lobes is None:
        raise ValueError("A supplied total can use regional flanks only for split lobes")
    if proximal and not fixed_total:
        raise ValueError("Proximal shares require a fixed total")
    if sections is not None and (sequence is None or not fixed_total):
        raise ValueError("Use the section reduction with its fixed sequence")
    if split_lobes is not None and (not fixed_total or ghost is not None):
        raise ValueError("Splitting lobes requires a fixed total without a ghost prior")
    if use_crosswind and sequence is not None:
        raise ValueError("Apply crosswind thinning when fitting the sequence, before partitioning")
    if sequence is None and (fixed_total or ghost is not None):
        raise ValueError("A fixed total or pooled ghost requires a sequence field")
    if sequence is not None and latent_power is not None:
        raise ValueError("A separate latent cloud cannot share a fixed sequence")
    data = design.table.data
    # If requested, the last declared unit is inferred only at calibration.
    count = len(design.names) - int(latent_power is not None)
    if count < 1:
        raise ValueError("Declare at least one directly mapped phase")
    direct = np.array([design.direct(j) for j in range(count)])
    samples = [data.subset(mask).canonical() for mask in direct]
    missing = tuple(name for name, sample in zip(design.names[:count], samples, strict=True)
                    if not len(sample.xy) or (len(design.names) > 1 and not valid_training(sample)))
    if sequence is not None and (missing or fixed_total):
        from . import fractions

        total = _sequence_logs(sequence, data.xy)
        if split_lobes is None:
            shares = fractions.fit(design, total, ghost=ghost, sections=sections, proximal=proximal)
        else:
            from . import lobes

            unit, angle, clockwise, counter = split_lobes
            shares = lobes.fit(design, total, unit, bisector_deg=float(angle),
                               branches=(clockwise, counter), sections=sections,
                               regional=regional, proximal=proximal)
        if hasattr(sequence, "at_xy"):
            shares._check(sequence)
        return Partition(design, sequence, shares, missing, ghost, fixed_total)
    if missing:
        raise ValueError(f"{missing[0]}: insufficient direct support for a separate field")
    if ghost is not None:
        raise ValueError("A ghost cannot have direct measurements")
    rows = np.flatnonzero(~direct.any(axis=0))
    obs = data.subset(rows)
    operators = [design.operators[i] for i in rows]
    if latent_power is not None:
        CloudPrior.from_training(obs, operators, count, latent_power)
    bases = []
    for sample in samples:
        base = method.fit(sample, design.table.vent[1])
        if len(samples) > 1:
            _compact(base)
        bases.append(base)
    pivot = np.array([np.median(s.log_value[~s.censored]) if (~s.censored).any() else 0.
                      for s in samples])
    predictions = np.empty((len(rows), len(bases)))
    for i in range(0, len(rows), 256):
        predictions[i:i + 256] = np.column_stack([_median(b, obs.xy[i:i + 256]) for b in bases])
    update = calibrate(predictions, pivot, obs, operators, latent_power=latent_power)
    return JointField(design, tuple(bases), pivot, update, rows)
