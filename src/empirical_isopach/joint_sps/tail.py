"""Restrict the unsupported lengthening of segmented SPS tails."""
from collections import Counter
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from ..models.footprints import LOG2
from ..thickness_area.terminal import GROWTH
from . import bounds, fit, templates


def _rescale(component, rate):
    """Move all subsequent segmented joins together, keeping the mapped core."""
    original = component.terminal["rate_per_km"]
    if not np.isfinite(rate) or rate < original:
        raise ValueError("Expected a finite nondecreasing decay rate")
    if rate == original:
        return component
    # The rank residual and one-octave sensitivity describe the source fit.
    terminal = dict(component.terminal, fitted_rate_per_km=original, rate_per_km=rate)
    return replace(component, terminal=terminal).segmented()


def _rate(c, original, offset, volume):
    """Undo at most one segment of extra decay length, only on volume growth."""
    k = c.terminal["rate_per_km"]
    high = min(GROWTH * k, original.terminal["rate_per_km"])
    if high <= k or c.volume(offset) <= volume:
        return k

    def excess(rate):
        return _rescale(c, rate).volume(offset) / volume - 1.

    if excess(high) >= 0.:
        return high
    return brentq(excess, k, high, xtol=1.e-12 * k)


def _shortfall(model, blocks):
    """Additional weighted squared log shortfall for each admissible package."""
    records = []
    for data, groups, weight, side, _ in blocks:
        count = np.asarray(list(map(len, groups)))
        take = np.repeat(np.arange(len(count)), count)
        first = count.cumsum() - count
        mask = np.full((len(take), len(model.components)), -np.inf)
        for i, group in enumerate(g for row in groups for g in row):
            mask[i, list(group)] = 0.
        positive = (~data.censored | data.lower_censored) & (side >= 0)
        lo = np.where(positive, data.log_value, -np.inf)[take]
        logs = model.log_components(data.xy)
        gap = np.maximum(0., lo - logsumexp(logs[take] + mask, axis=1))
        w = weight / np.hypot(LOG2, data.log_sd)**2
        records.append((data.xy, mask, first, take, w, lo, gap))

    def evaluate(candidate):
        total = 0.
        for xy, mask, first, take, weight, lo, gap in records:
            logs = candidate.log_components(xy)
            new = np.maximum(0., lo - logsumexp(logs[take] + mask, axis=1))
            # Each visit is counted once even with competing interpretations.
            total += weight @ np.maximum.reduceat(new**2 - gap**2, first)
        return max(0., float(total))
    return evaluate


def stabilize(original, model, table=None, sections=None):
    """Keep section-constrained amplitudes, owners, native maps and anchors fixed.

    Both models must be the matched segmented fits from the same training set,
    respectively before and after the censored section calibration.
    """
    if original.owners != model.owners or tuple(original.volumes) != tuple(model.volumes):
        raise ValueError("Expected matching components")
    if (table is None) != (sections is None) or (table is None and model.owners != ("Survey",)):
        raise ValueError("Expected the training phase register and sections")
    if any((not c.terminal.get("segmented") or "fitted_rate_per_km" in c.terminal)
           for c in (*original.components, *model.components)):
        raise ValueError("Expected unmodified segmented curves")
    blocks = list(bounds._terms(model, table, sections))
    checks = [_shortfall(model, blocks)]
    if table is not None:
        # Also protect observed section shortfalls when missing phases only
        # allow a cap on the mapped subtotal. Never fit a fabricated surplus.
        all_parts = (tuple(range(len(model.components))),)
        d = sections.data
        n = len(d.xy)
        counts = Counter(map(tuple, d.xy))
        weights = np.array([1. / counts[tuple(x)] for x in d.xy])
        checks.append(_shortfall(model, [(d, [all_parts] * n, weights, np.zeros(n), None)]))

    def check(candidate):
        return max(measure(candidate) for measure in checks)

    mass = np.asarray(list(original.volumes.values()))
    rates = [_rate(c, old, w, v) for c, old, w, v in
             zip(model.components, original.components, model.offsets, mass, strict=True)]

    def propose(strength):
        parts = []
        for c, high in zip(model.components, rates, strict=True):
            low = c.terminal["rate_per_km"]
            parts.append(_rescale(c, low + (high - low) * strength))
        return replace(model, components=tuple(parts))

    trial = propose(1.)
    strength = 1.
    if check(trial) > 1.:
        # Every prediction is nonincreasing in the common step.
        root = brentq(lambda u: check(propose(u)) - 1., 0., 1., xtol=1.e-6)
        strength = max(0., root - 1.e-6)
        trial = propose(strength)

    accepted = []
    for old, c, w in zip(model.components, trial.components, model.offsets, strict=True):
        if old is c or bounds._safe(old.grid(w), c.grid(w), c.observations):
            accepted.append(c)
        else:
            accepted.append(old)
    result = replace(model, components=tuple(accepted))
    return result, dict(strength=strength, shortfall=check(result),
                        retained=[c.name for c, proposed in zip(accepted, trial.components, strict=True)
                                  if c is not proposed])


def fit_survey(data, latitude, *, resolution=(289, 480)):
    """Apply the evidence limit to a training-only survey."""
    c = bounds._survey_template(data, latitude, resolution)
    if c is None:
        return None, dict(status="no survey anchor")
    original = fit.Joint((c.segmented(),), np.zeros(1), None, 0, (), "")
    model, info = bounds.refine(original)
    trial, report = stabilize(original, model)
    return trial, dict(info, tail=report)


def fit_joint(table, *, resolution=(289, 480), split=None, exclude=()):
    """Fit a joint stack with a training-only volume reference."""
    prep = templates.prepare(table, resolution=resolution, split=split, exclude=exclude)
    if not prep[3]:
        return None, dict(status="no named anchor")
    original = fit.assemble(table, *prep)[1]
    model, info = bounds.refine(original, table, prep[0])
    trial, report = stabilize(original, model, table, prep[0])
    return trial, dict(info, tail=report)
