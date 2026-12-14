"""Targeted expansion of sector floors without restricting the probability law."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .enco_sector import TOL


def validate(old):
    if (old.ndim != 2 or not all(old.shape) or np.isnan(old).any() or (old > 0.).any()
            or np.any(old[:, 1:] > old[:, :-1]+TOL)):
        raise ValueError("Invalid log probabilities or order")


def select(loga, old, count=16):
    """Rank by log weight and by log(w p (1-p)) at each registered threshold."""
    validate(old)
    if (loga.shape != (len(old),) or np.isnan(loga).any() or np.isposinf(loga).any()
            or not isinstance(count, int) or not 0 < count <= len(loga)):
        raise ValueError("Invalid group weights or selection count")
    with np.errstate(divide="ignore"):
        log_variance = old+np.log(-np.expm1(old))
    scores = np.column_stack((loga, loga[:, None]+log_variance))
    ranked = np.argsort(-scores, axis=0, kind="stable")[:count]
    flags = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(flags, ranked, True, axis=0)
    chosen = np.flatnonzero(np.any(flags, axis=1))
    if not count <= len(chosen) <= count*scores.shape[1]:
        raise ArithmeticError("Inconsistent selection size")
    return chosen, flags[chosen]


@dataclass(frozen=True)
class Totals:
    weight: np.ndarray
    old: np.ndarray
    new: np.ndarray
    mask: np.ndarray
    direct: np.ndarray
    previous: np.ndarray
    gain: np.ndarray
    selected_old: np.ndarray
    selected_new: np.ndarray
    selected_mass: float
    discrepancy: np.ndarray


def summarize(loga, old, chosen, expansion):
    """Apply per-label improvements and independently reassemble the gains."""
    validate(old)
    validate(expansion)
    if (loga.shape != (len(old),) or not np.isfinite(logsumexp(loga))
            or chosen.ndim != 1 or not np.issubdtype(chosen.dtype, np.integer)
            or not len(chosen) or np.any(chosen < 0) or np.any(chosen >= len(old))
            or len(np.unique(chosen)) != len(chosen)
            or expansion.shape != (len(chosen), old.shape[1])):
        raise ValueError("Expected aligned unique labels and a finite normalizer")

    weight = loga-logsumexp(loga)
    if abs(logsumexp(weight)) > TOL:
        raise ArithmeticError("Failed weight normalization")
    mask = np.zeros(len(old), dtype=bool)
    mask[chosen] = True
    new = old.copy()
    new[chosen] = np.maximum(old[chosen], expansion)
    validate(new)
    previous, direct = (logsumexp(weight[:, None]+p, axis=0) for p in (old, new))
    prior, updated = old[chosen], new[chosen]
    delta = np.full_like(updated, -np.inf)
    improve = updated > prior
    delta[improve] = updated[improve]+np.log(-np.expm1(prior[improve]-updated[improve]))
    w = weight[chosen, None]
    gain, selected_old, selected_new = (logsumexp(w+p, axis=0) for p in (delta, prior, updated))
    incremental = np.logaddexp(previous, gain)
    np.testing.assert_allclose(direct, incremental, atol=TOL, rtol=0.)
    np.testing.assert_array_equal(new[~mask], old[~mask])
    discrepancy = np.zeros_like(direct)
    finite = np.isfinite(direct)
    discrepancy[finite] = np.abs(direct[finite]-incremental[finite])
    if (direct < previous-TOL).any() or (direct > TOL).any():
        raise ArithmeticError("Impossible update of conditional floors")
    return Totals(weight, old, new, mask, direct, previous, gain, selected_old, selected_new,
                  float(np.exp(logsumexp(w))), discrepancy)
