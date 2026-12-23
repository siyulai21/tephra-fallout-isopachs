"""Conditional joint reconstruction of positive phase fields on a common Earth."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from ..core.likelihood import normal_log_event
from ..core.phases import Design
from ..core.validation import valid_training
from .wrapped_angular import gap_thinning
from .wrapped_angular.reach import ProtectedReach
from .wrapped_angular.regional import Posterior
from .wrapped_angular.trend import TransportTrend


_LOG2 = np.log(2.)


def _compact(base):
    """Discard dense coefficient matrices before fitting the next phase."""
    if isinstance(base, Posterior):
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


def calibrate(base_log_cm, pivot, observations, operators):
    """One event per residual reading. Alternative sums compete within that event.

    Inputs are the n x k direct-fit predictions at the n remaining sites, the k
    reference thicknesses (both in natural log cm), and the remaining evidence.
    The model discrepancy is a working scale for log thickness, not a site error.
    """
    n, k = base_log_cm.shape
    if n == 0:
        return Calibration(np.zeros((k, 2)), (), 0.)
    counts = np.array(list(map(len, operators)))
    indices = np.repeat(np.arange(n), counts)
    starts = np.cumsum(counts) - counts
    mask = np.full((len(indices), k), -np.inf)
    for i, group in enumerate(g for op in operators for g in op):
        mask[i, list(group)] = 0.
    obs = observations.subset(indices)
    sigma = np.hypot(_LOG2, obs.log_sd)

    def scores(params):
        log_cm = transform(base_log_cm, pivot, params.reshape(k, 2))
        means = logsumexp(log_cm[indices] + mask, axis=1)
        return normal_log_event(obs.log_value, means, sigma, obs.censored,
                                obs.lower_censored, obs.interval_log_upper)

    def loss(params):
        terms = np.logaddexp.reduceat(scores(params), starts) - np.log(counts)
        penalty = params.reshape(k, 2) / [_LOG2 / 2., _LOG2]
        return .5 * np.sum(penalty**2) - terms.sum()

    # A mixture or a large sum residual can have competing allocations. Include
    # one start favouring each contributing phase. This is a local MAP search.
    seeds = [np.zeros((k, 2))]
    for j in np.unique(np.where(np.isfinite(mask))[1]):
        seed = seeds[0].copy()
        seed[j, 0] = _LOG2
        seeds.append(seed)
    bounds = [(-_LOG2, _LOG2), (-1., 1.)] * k
    results = [minimize(loss, s.ravel(), method="L-BFGS-B", bounds=bounds) for s in seeds]
    good = [r for r in results if r.success and np.isfinite(r.fun)]
    if not good:
        raise RuntimeError(f"Phase calibration failed: {results[0].message}")
    best = min(good, key=lambda r: r.fun)
    logp = scores(best.x)
    weights = np.exp(logp - np.logaddexp.reduceat(logp, starts)[indices])
    return Calibration(best.x.reshape(k, 2), tuple(np.split(weights, starts[1:])), float(best.fun))


@dataclass(frozen=True)
class JointField:
    design: Design
    bases: tuple
    pivot: np.ndarray
    calibration: Calibration
    coupled_rows: np.ndarray

    def phase_logs(self, xy, *, independent=False):
        """Rows are WGS84 LAEA points in km, columns follow design.names."""
        xy = np.asarray(xy, float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError("Expected finite xy in km with shape (n, 2)")
        result = np.empty((len(xy), len(self.bases)))
        for i in range(0, len(xy), 256):
            points = xy[i:i + 256]
            result[i:i + 256] = np.column_stack([_median(b, points) for b in self.bases])
        if independent:
            return result
        return transform(result, self.pivot, self.calibration.coefficients)

    def calibration_rank(self):
        """Local rank of log sums with fixed assignments, excluding mixtures and priors."""
        fixed = [i for i in self.coupled_rows if len(self.design.operators[i]) == 1]
        if not fixed:
            return 0
        xy = self.design.table.data.xy[fixed]
        base = self.phase_logs(xy, independent=True)
        logs = transform(base, self.pivot, self.calibration.coefficients)
        jac = np.zeros_like(base)
        for row, i in enumerate(fixed):
            idx = list(self.design.operators[i][0])
            values = logs[row, idx]
            jac[row, idx] = np.exp(values - logsumexp(values))
        return int(np.linalg.matrix_rank(np.c_[jac, jac*np.tanh((self.pivot - base)/2.)]))

    def total_cm(self, xy):
        return np.exp(self.phase_logs(xy)).sum(axis=1)


def fit(design: Design):
    """Condition on named phases, then update their scales and thinning jointly.

    A direct reading enters only its own gap-thinning fit. No allocation of
    measured totals is passed to a phase as synthetic evidence.
    """
    data = design.table.data
    direct = np.array([design.direct(j) for j in range(len(design.names))])
    samples = [data.subset(mask).canonical() for mask in direct]
    for name, sample in zip(design.names, samples, strict=True):
        if not len(sample.xy) or (len(samples) > 1 and not valid_training(sample)):
            raise ValueError(f"{name}: insufficient direct support for a separate field")
    bases = []
    for sample in samples:
        base = gap_thinning.fit(sample, design.table.vent[1])
        if len(samples) > 1:
            _compact(base)
        bases.append(base)
    pivot = np.array([np.median(s.log_value[~s.censored]) if (~s.censored).any() else 0.
                      for s in samples])
    rows = np.flatnonzero(~direct.any(axis=0))
    obs = data.subset(rows)
    predictions = np.empty((len(rows), len(bases)))
    for i in range(0, len(rows), 256):
        predictions[i:i + 256] = np.column_stack([_median(b, obs.xy[i:i + 256]) for b in bases])
    update = calibrate(predictions, pivot, obs, [design.operators[i] for i in rows])
    return JointField(design, tuple(bases), pivot, update, rows)
