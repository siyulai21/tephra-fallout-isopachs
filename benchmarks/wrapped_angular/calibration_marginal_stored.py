"""Repeat conditional probes with one stored geometry for every matrix and mean."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from src.empirical_isopach.models.wrapped_angular.geometry import (
    NOISES, SCALES, basis, local_kernel, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES, screen
from .calibration_continuation import summary
from .calibration_events import gaussian_block
from .calibration_marginal_gaussian import conditional, completion, single_control
from .calibration_marginal_ratio import summarize
from .calibration_marginal_sampling import SINGLES, components, digest_array, single_weights
from .calibration_marginal_sites import SHAPE, probability
from .calibration_occupancy_match import GROUPS, SHAPE_COUNT
from .calibration_receipts import require
from .calibration_tilt import log_mass, proposal


def geometry(field, expected):
    """Require the exact original stored values at all call sites."""
    axis, law = field.axis, field.continuation
    require(summary(axis, law) == expected, "Mismatched stored geometry")
    return axis, law


@dataclass(frozen=True)
class LabelBlock:
    means: np.ndarray
    signal: np.ndarray
    independent: float
    prior: np.ndarray
    log_weight: float
    matrix: np.ndarray
    probe: np.ndarray
    target: np.ndarray


def model(data, xy, field, expected):
    """A single matrix supplies both the reading covariance and the regional cross term."""
    axis, law = geometry(field, expected)
    points = data.xy * [1./axis, axis]
    local = {length: local_kernel(points, points, length) for f, length, _ in ARCHIVES if f}
    for scale in SCALES:
        means = transported_mean(data.xy, axis, scale, law)
        target = transported_mean(xy, axis, scale, law)
        for amplitude, power in GEOMETRIES:
            geometry(field, expected)
            matrix = basis(data.xy, axis, scale, amplitude, power, "wrapped", law)
            probe = basis(xy, axis, scale, amplitude, power, "wrapped", law)
            gram = matrix @ matrix.T
            for noise in NOISES:
                for f, length, weight in ARCHIVES:
                    signal = gram + f*noise*noise*local[length] if f else gram
                    yield LabelBlock(means, signal, noise*np.sqrt(1.-f), law.log_shape_prior,
                                     np.log(weight), matrix, probe, target)
    geometry(field, expected)


def direct(data, block, law):
    """Independently condition on a completed report vector and compare all five probes."""
    event = data.censored
    y = data.log_value.copy()
    y[data.interval] = .5*(y[data.interval] + data.interval_log_upper[data.interval])
    y[event & ~data.interval] -= .5
    order = law.order
    k = block.signal + np.diag(block.independent**2 + data.log_sd**2 + 1.e-9)
    cov = block.matrix @ block.probe.T
    examples = [0, len(block.means)//2, len(block.means)-1]
    solution = np.linalg.solve(k, np.column_stack(((y-block.means[examples]).T, cov)))
    targets = block.target[examples] + solution[:, :len(examples)].T @ cov
    residual = np.sum(block.probe**2, axis=1) - np.sum(solution[:, len(examples):]*cov, axis=0)
    innovation = np.linalg.solve(law.factor, (y[event][order]-law.event[examples]).T)
    via_event = law.mean[examples] + innovation.T @ law.innovation
    mean_error = float(np.max(np.abs(targets-via_event)))
    var_error = float(np.max(np.abs(residual-law.variance)))
    require(mean_error <= 1.e-8 and var_error <= 1.e-8 and np.min(residual) > 0.,
            "Full completed-reading reference differs")
    return mean_error, var_error


def joint(data, block):
    """Recheck the strictly ordered event proposal and the independent Gaussian block."""
    b = block
    law = conditional(data, b.means, b.signal, b.independent, b.prior, b.matrix, b.probe,
                      b.target, b.log_weight)
    ll, event, covariance, _ = gaussian_block(data, b.means, b.signal, b.independent)
    values = data.log_value[data.censored]
    lo = np.where(data.interval[data.censored], values, -np.inf)
    hi = np.where(data.interval[data.censored], data.interval_log_upper[data.censored], values)
    sd = np.sqrt(np.diag(covariance))
    lp = log_mass((lo-event)/sd, (hi-event)/sd)
    np.testing.assert_allclose(ll+lp.sum(axis=1), screen(data, b.means, b.signal, b.independent),
                               atol=2.e-9, rtol=2.e-11)
    point = ll + b.prior + b.log_weight
    order = np.lexsort((data.row_ids[data.censored], logsumexp(point[:, None]+lp, axis=0)))
    np.testing.assert_array_equal(law.order, order)
    chol = np.linalg.cholesky(covariance[np.ix_(order, order)])
    scale = np.diag(chol)
    panel = proposal((lo[order]-event[:, order])/scale, (hi[order]-event[:, order])/scale,
                     np.tril(chol/scale[:, None], -1))
    lower, upper = law.limits()
    for obtained, expected in ((lower, panel.a), (upper, panel.b), (law.point, point), (law.factor, chol)):
        np.testing.assert_allclose(obtained, expected, atol=1.e-10, rtol=1.e-12)
    return law, panel, point+panel.log_upper


def repeat(case, name, data, xy, cuts, field, expected):
    data = data.canonical()
    require(data.censored.any() and not data.censored.all()
            and not np.any(data.lower_censored & ~data.interval), "Unexpected report classes")
    laws, panels, mass, errors = [], [], [], []
    for block in model(data, xy, field, expected):
        law, panel, score = joint(data, block)
        errors.append(direct(data, block, law))
        laws.append(law)
        panels.append(panel)
        mass.append(score)
    require(np.shape(mass) == (GROUPS, SHAPE_COUNT), "Incomplete joint law")
    log_mass_all = np.concatenate(mass)
    streams, indices = components(log_mass_all, case)
    assigned, shape = divmod(indices, SHAPE_COUNT)
    logs = np.full_like(indices, np.nan, dtype=float)
    values = np.full((*indices.shape, *SHAPE), np.nan)
    event_count = int(data.censored.sum())
    single = event_count == 1
    require(single == (name in SINGLES), "Changed one-event roster")
    controls, extra = [], {}
    mean_change, var_change = np.max(errors, axis=0)
    details = dict(direct_mean_error=float(mean_change), direct_variance_error=float(var_change))
    if single:
        weights, details["quadrature_omitted"] = single_weights(log_mass_all, panels)

    error = violation = 0.
    for i, (law, panel) in enumerate(zip(laws, panels, strict=True)):
        for k in (0, 1):
            bins = np.flatnonzero(assigned[k] == i)
            if not len(bins):
                continue
            uniforms = streams[k].random((len(bins), event_count))
            mu, ratio, check, outside = completion(law, panel, shape[k, bins], uniforms)
            error, violation = max(error, check), max(violation, outside)
            logs[k, bins] = ratio
            values[k, bins] = probability(mu, law.variance, cuts)
        if single:
            active = weights[i] > 0.
            if active.any():
                controls.append((weights[i, active], panel.a[active, 0], panel.b[active, 0],
                                 law.mean[active], law.innovation[0], law.variance))

    require(np.isfinite(logs).all() and np.isfinite(values).all(), "Incomplete CDF or importance ratio")
    ratio = np.exp(logs)
    details.update(components_sha256=digest_array(indices, "<i4"), ratio_sha256=digest_array(logs, "<f8"),
                   conditional_sha256=digest_array(values, "<f8"), underflows=int((ratio == 0.).sum()),
                   max_log_ratio=float(logs.max()), ratio_error=error, event_error=violation,
                   sampled_components=int(np.unique(indices).size), sampled_groups=len(np.unique(assigned)),
                   groups=len(laws), smallest_variance=float(min(v.variance.min() for v in laws)))
    if single:
        q = [single_control(controls, cuts, n) for n in (24, 48)]
        if np.abs(q[-1]-q[-2]).max() > 1.e-7:
            q.extend(single_control(controls, cuts, n) for n in (96, 192))
        extra["quadrature"] = np.stack(q)
    return dict(**summarize(ratio, values), **extra), details
