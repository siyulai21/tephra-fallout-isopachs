"""Deterministic sensitivity to opposing variances, with a joint likelihood-ratio bound."""

from math import e, fsum, log, pi, sqrt

import numpy as np

from src.empirical_isopach.models.wrapped_angular.geometry import (
    BEARING_INDEX, CROSSWIND_POLAR, LOCAL_DIRECTION, PRIOR, SHAPES, Continuation, basis, transported_mean,
)
from .calibration_receipts import require


MIN_VARIANCE = .3**2/2.
MAX_ETA = 49.
BOX_NOISE = 1.4
BOX_PRIOR = 1./6144.


def summary(axis, geometry):
    """Keep binary64 source values, including every opposing variance."""
    return dict(axis=float(axis), mode=geometry.mode, inner_radius_km=float(geometry.inner_radius_km),
                support=float(geometry.support), upwind_variance=list(map(float, geometry.upwind_variance)))


def prior(saved, regenerated):
    """Use ordinary and alternate branch fractions before applying shape weights."""
    a, b = (np.asarray(state.upwind_variance) for state in (saved, regenerated))
    require(saved.mode == regenerated.mode and saved.mode in (CROSSWIND_POLAR, LOCAL_DIRECTION)
            and a.shape == b.shape == (16,), "Expected matched polar continuations")
    low, high = np.minimum(a, b), np.maximum(a, b)
    gap = high-low
    distance = gap/((1.+low)*(1.+high))
    ordinary = np.log1p(gap/(1.+low))
    extra = np.log1p(np.divide(gap, low*(1.+high), out=np.zeros_like(low), where=low > 0.))
    exact = np.r_[ordinary[BEARING_INDEX], np.tile(extra[BEARING_INDEX], 2)]
    weights = PRIOR*distance[BEARING_INDEX]
    changed = (low == 0.) & (high > 0.)
    left, right = saved.log_shape_prior, regenerated.log_shape_prior
    positive = np.isfinite(left) & np.isfinite(right)
    lost = np.isfinite(left) ^ np.isfinite(right)
    absolute = np.abs(np.exp(left)-np.exp(right))
    direct = np.abs(left[positive]-right[positive])
    require(np.allclose(absolute, np.r_[weights, np.tile(.5*weights, 2)], atol=1.e-15, rtol=1.e-12),
            "Prior change conflicts with branch formula")
    require(np.allclose(direct, exact[positive], atol=1.e-12, rtol=1.e-12),
            "Log prior change conflicts with branch formula")
    require(lost.sum() == 2*changed[BEARING_INDEX].sum(), "Different zero shape support")
    return dict(max_variance_change=float(gap.max()), changed_bearings=int(np.count_nonzero(gap)),
                changed_prior_support=int(lost.sum()), max_common_log_change=float(exact[positive].max()),
                max_weight_change=float(weights.max()), prior_tv=fsum(weights),
                direct_max_log_difference=float(np.max(np.abs(direct-exact[positive]))),
                direct_tv_difference=abs(.5*fsum(absolute)-fsum(weights)))


def box(data):
    """Bounded one-sided windows have unit width in natural log cm."""
    lo, hi = data.log_value.copy(), data.log_value.copy()
    lo[data.censored & ~data.lower_censored] -= 1.
    hi[data.lower_censored] += 1.
    hi[data.interval] = data.interval_log_upper[data.interval]
    require(np.all((hi > lo) == data.censored), "Invalid evidence box")
    return lo, hi


def evidence_inputs(data, axis, geometry):
    """Use one still-air label. Store enough to repeat the density lower bound."""
    r = np.linalg.norm(data.xy*[1./axis, axis], axis=1)
    q = np.hypot(r, 192.)
    mean = log(100.)+np.log1p(q/1.e4)-np.log1p(192./1.e4)-3.*np.log(q/192.)-(q-192.)/1.e4
    j = SHAPES.index((10000., 0., 0.))
    reference = transported_mean(data.xy, axis, 192., geometry)[j]
    np.testing.assert_allclose(mean, reference, rtol=0., atol=1.e-12)
    actual = float(np.exp(geometry.log_shape_prior[j])*.5/64.)
    require(actual >= BOX_PRIOR-1.e-15, "Isotropic witness prior below its lower bound")
    features = basis(data.xy, axis, 192., 1., 2., continuation=geometry)
    diagonal = np.sum(features**2, axis=1)+BOX_NOISE**2+data.log_sd**2+1.e-9
    lo, hi = box(data)
    endpoints = np.maximum(np.abs(lo-mean), np.abs(hi-mean))
    return dict(diagonal=diagonal.tolist(), residual=endpoints.tolist(), width=(hi-lo).tolist(),
                selected_prior=actual, mean_error=float(np.max(np.abs(mean-reference))))


def evidence(diagonal, residual, width):
    """One lower bound on log p, with exact readings handled as density values."""
    diag, delta, spans = map(np.asarray, (diagonal, residual, width))
    require(diag.ndim == 1 and len(diag) > 0 and diag.shape == delta.shape == spans.shape and
            np.all(np.isfinite((diag, delta, spans))) and np.all(diag >= BOX_NOISE**2)
            and np.all(delta >= 0.) and np.all(spans >= 0.), "Bad Gaussian control box")
    m = int((spans == 0.).sum())
    normalization = -.5*m*log(2.*pi*MIN_VARIANCE)
    log_size = fsum(np.log(spans[spans > 0.]))
    density = -.5*fsum(np.log(2.*pi*diag)+delta**2/BOX_NOISE**2)
    floor = log(BOX_PRIOR)-normalization+log_size+density
    require(floor <= 0. and np.isfinite(floor), "Invalid likelihood lower bound")
    return dict(sites=len(diag), exact=m, log_normalization=normalization, log_box=log_size,
                log_density=density, log_floor=floor)


def sensitivities(n, displacement, log_weight, log_probability):
    require(n >= 1 and displacement >= 0. and log_weight >= 0. and log_probability <= 0.,
            "Invalid sensitivity inputs")
    d = sqrt(n/MIN_VARIANCE)*displacement
    value = 2.*log_weight+.5*d*d+2.*d*sqrt(-2.*log_probability)+d/sqrt(e)
    slope = sqrt((1./16.+n/MIN_VARIANCE)/(2.*pi))
    return dict(max_log_cm=displacement, shift=d, state_tv=min(1., value),
                cdf_movement=slope*displacement, cdf_upper=min(1., value+slope*displacement))


def compare(record):
    stored, fresh = record["saved"], record["recomputed"]
    matching = {name+"_same": stored[name] == fresh[name]
                for name in ("axis", "mode", "inner_radius_km", "support")}
    if not all(matching.values()):
        return dict(**matching, status="different-geometry")
    old, new = [Continuation(**{k: v for k, v in geometry.items() if k != "axis"})
                for geometry in (stored, fresh)]
    changes = prior(old, new)
    details = record["box"]
    base = evidence(details["diagonal"], details["residual"], details["width"])
    if changes["changed_prior_support"]:
        return dict(**matching, **changes, **base, status="different-support")
    upper = sensitivities(base["sites"], .75*MAX_ETA*changes["max_variance_change"],
                          changes["max_common_log_change"], base["log_floor"])
    return dict(**matching, **changes, **base, **upper, status="complete")
