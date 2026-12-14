"""Audit how discrete posterior screening affects an extreme volume tail.

All Enco fitting rows have point likelihoods. Enumerate and condition every
Gaussian component independently, including those excluded by the two
production screens, then compare bounded probabilities and volume moments.
"""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.field import Coefficients, RegionalField
from src.empirical_isopach.models.wrapped_angular.geometry import (
    BANDS, CROSSWIND_POLAR, LOCAL_DIRECTION, NORMALIZED_TRANSPORT, TAPERED_ADVECTION,
    NOISES, REFERENCE_ORDERS, SCALES, SHAPES,
    Continuation, basis, local_kernel, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.integrate import RULES
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES
from .enco_tail import archived, cases, shape_parameters, summarize, tangent


def condition_all(data, domain, mode, *, scales=SCALES, noises=NOISES,
                  geometries=GEOMETRIES, archives=ARCHIVES):
    """Direct Gaussian conditioning using whitened residuals and design matrices."""
    if data.censored.any():
        raise ValueError("Full Gaussian conditioning requires point likelihoods")
    axis = domain.axis_scale
    continuation = Continuation.from_training(mode, data.xy, axis)
    d = data.canonical()
    xy = d.xy * [1/axis, axis]
    local = {length: local_kernel(xy, xy, length) for f, length, _ in archives if f}
    parts, scores, start = [], [], 0
    for scale in scales:
        mean = transported_mean(d.xy, axis, scale, continuation)
        residual = d.log_value[None, :] - mean
        for amplitude, power in geometries:
            design = (scale, amplitude, power)
            b = basis(d.xy, axis, *design, "wrapped", continuation)
            signal = b @ b.T
            for noise, (fraction, length, prior) in product(noises, archives):
                cov = signal + np.diag(d.log_sd**2 + noise**2 * (1-fraction) + 1.e-9)
                if fraction:
                    cov += fraction * noise**2 * local[length]
                chol = np.linalg.cholesky(cov)
                whitened = solve_triangular(chol, residual.T, lower=True)
                projected = solve_triangular(chol, b, lower=True)
                # Equal prior across geometry, noise and scale. Drop common constants.
                logw = (-.5 * (whitened**2).sum(axis=0) - np.log(np.diag(chol)).sum()
                        + np.log(prior) + continuation.log_shape_prior)
                shape = np.arange(len(logw))
                parts.append(Coefficients(design, start+shape, shape, whitened.T @ projected,
                                          np.eye(b.shape[1]) - projected.T @ projected))
                scores.append(logw)
                start += len(logw)
    logw = np.concatenate(scores)
    logw -= logsumexp(logw)
    # Extremely unlikely components can underflow in double precision.
    # Keep their log weights to check the integrated moment independently.
    return RegionalField(axis, np.exp(logw), parts, "wrapped", continuation), logw


def retained(weights):
    """Replicate the probability screen and the subsequent relative weight floor."""
    order = np.argsort(-weights)
    end = max(96, 1 + np.searchsorted(np.cumsum(weights[order]), .99999))
    screened = order[:end]
    keep = np.zeros(len(weights), dtype=bool)
    keep[screened] = weights[screened] / weights[screened].sum() > 1.e-8
    return keep


def residual_norm(design, support):
    """Uniform Euclidean norm bound for all basis entries except the intercept."""
    _, amplitude, power = design
    reference = 1.+np.sum(REFERENCE_ORDERS.astype(float)**(-2.*power))
    # Local cosine/sine pairs have norm no greater than support/order.
    extra = support**2*np.sum(REFERENCE_ORDERS.astype(float)**(-2.))
    return np.sqrt(amplitude**2*len(BANDS)*reference/3. + extra)


def moment_ceiling(full, logw, domain):
    """A loose, mesh-free upper bound for either corrected transport law.

    Requires the directly conditioned standard-normal coefficient prior.
    Writing B = [4,u], covariance C <= I gives u C_rest u' <= ||u||².
    Complete the remaining linear term against the uniform norm bound.
    """
    if full.continuation.mode not in (NORMALIZED_TRANSPORT, TAPERED_ADVECTION):
        raise ValueError("The original transport has no 100(s/q)^2 envelope")
    log_ceiling = np.empty(len(logw))
    for g in full.groups:
        s = g.design[0]
        c = g.covariance
        norm = residual_norm(g.design, full.continuation.support)
        shift = np.linalg.norm(g.beta[:, 1:]+4.*c[1:, 0], axis=1)
        correction = 4.*g.beta[:, 0]+8.*c[0, 0]+norm*shift+.5*norm**2
        # Integrate the common 100(s/q)^2 envelope on the complete disk.
        volume = 1.e-3*np.pi*s**2*np.log1p((domain.rho_max/s)**2)
        log_ceiling[g.index] = np.log(volume)+correction
    return np.exp(logsumexp(logw+log_ceiling))


def wedge_log_floor(group, r0, r1, half_width, support=0., mode=CROSSWIND_POLAR):
    """A spatially uniform lower bound on mean log thickness inside a downwind wedge.

    Requires bearings within half_width of this shape and exterior radii.
    """
    scale = group.design[0]
    reach, e, _ = np.asarray(SHAPES)[group.shape % len(SHAPES)].T
    alpha = 1./(reach*(1.-e))
    q0, q1 = np.hypot([r0, r1], scale)
    # Along-wind chord projection >= r * c throughout this wedge. The upper
    # bound on q-s-e*r*c is convex in r and maximal at one of its endpoints.
    c = np.cos(half_width)*np.sqrt(1.-(r1/(2.*6371.007180918))**2)
    worst = np.maximum(q0-scale-e*r0*c, q1-scale-e*r1*c)
    log_kernel = (np.log(100.) + np.log1p(alpha*q0) - np.log1p(alpha*scale)
                  - 3.*np.log(q1/scale) - alpha*worst)
    if mode == NORMALIZED_TRANSPORT:
        log_kernel -= alpha*scale*(1.-np.sqrt(1.-e**2))
    elif mode not in (CROSSWIND_POLAR, LOCAL_DIRECTION):
        raise ValueError("Wedge requires the original or normalized polar kernel")
    # Use full opposing-bearing variance and the strongest of the three
    # possible geometric dilution penalties, even on a less diluted branch.
    deflection = 1.-r0*c/q0
    spread = e/(1.-e)*(1.-scale/q1)
    log_kernel -= 3.*np.log1p(spread*(scale/q0)*(deflection/2.)**3)
    log_kernel -= 3.*np.log1p(spread*deflection)
    # The covariance normalization matches the three-harmonic variance.
    # Bound each radial step and angular taper by one, then apply Cauchy.
    norm = residual_norm(group.design, support)
    return log_kernel + 4.*group.beta[:, 0] - norm*np.linalg.norm(group.beta[:, 1:], axis=1)


def wedge_bound(full, logw, domain, r0=800., r1=900., half_width_deg=.5):
    """Independent lower bound on the unscreened expected volume without a mesh."""
    if (full.continuation.mode not in (CROSSWIND_POLAR, LOCAL_DIRECTION, NORMALIZED_TRANSPORT)
            or not full.continuation.inner_radius_km <= r0 < r1 < min(domain.rho_max, 2.*6371.007180918)
            or not 0. < half_width_deg < 90.):
        raise ValueError("The lower bound requires an exterior wedge and a supported polar mean")
    half_width = np.deg2rad(half_width_deg)
    area = (r1**2-r0**2)*half_width
    floor = np.zeros(len(logw))
    for group in full.groups:
        floor[group.index] = wedge_log_floor(group, r0, r1, half_width, full.continuation.support,
                                             full.continuation.mode)
    contribution = logw + floor + np.log(area*1.e-5)
    j = np.argmax(contribution)
    group = next(g for g in full.groups if j in g.index)
    shape = group.shape[np.flatnonzero(group.index == j)[0]]
    reach, e, angle = SHAPES[shape % len(SHAPES)]
    return dict(inner_radius_km=r0, outer_radius_km=r1, half_width_deg=half_width_deg,
                area_km2=area, components=len(logw), underflowed_weights=int((np.exp(logw) == 0.).sum()),
                expectation_floor_km3=np.exp(logsumexp(contribution)),
                log_expectation_floor_km3=logsumexp(contribution),
                largest_term=dict(component_index=int(j), scale_km=group.design[0], reach_km=reach,
                                  eccentricity=e, bearing_deg=np.rad2deg(angle),
                                  posterior_weight=np.exp(logw[j]), log_cm_floor=floor[j],
                                  contribution_floor_km3=np.exp(contribution[j])))


def point_surveys(root):
    """Apply the same exterior region to every survey with an exact point likelihood."""
    for slug, record in sorted(cases(root).items()):
        data, meta = audited_data(record["path"])
        if data.censored.any():
            continue
        reference, domain, _, report, _ = archived(record["folder"])
        if report["input_sha256"] != meta["input_sha256"]:
            raise ValueError(f"{slug} fitting table changed")
        mode = reference.continuation.mode
        full, logw = condition_all(data, domain, mode)
        keep = retained(full.weights)
        mass = full.weights[keep].sum()
        np.testing.assert_allclose(np.sort(full.weights[keep]/mass), np.sort(reference.weights),
                                   rtol=2.e-8, atol=0.)
        bound = wedge_bound(full, logw, domain)
        dominant = bound.pop("largest_term")
        yield dict(slug=slug, input_sha256=meta["input_sha256"], mode=mode,
                   retained_components=int(keep.sum()), retained_mass=mass, **bound,
                   **{"largest_" + k: v for k, v in dominant.items()})
        del full, logw


def normalization_check(original, normalized, domain):
    """Test the shift identity in every component, including underflowed masses.

    The constant column of the basis is 4, so subtracting D from the transport
    log mean adds D/4 times this column to the observation-space residual.
    """
    (old, log0), (new, log1) = original, normalized
    predicted = log0.copy()
    beta_error = covariance_error = 0.
    for g, h in zip(old.groups, new.groups, strict=True):
        if g.design != h.design:
            raise ValueError("Component designs changed")
        np.testing.assert_array_equal(g.index, h.index)
        np.testing.assert_array_equal(g.shape, h.shape)
        covariance_error = max(covariance_error, np.max(np.abs(g.covariance-h.covariance)))
        shift = shape_parameters(g.shape, g.design[0])[-1]/4.
        change = -g.covariance[:, 0].copy()
        change[0] += 1.
        beta_error = max(beta_error, np.max(np.abs(g.beta + shift[:, None]*change - h.beta)))
        predicted[g.index] -= shift*g.beta[:, 0] + .5*change[0]*shift**2
    ratio = logsumexp(predicted)
    predicted -= ratio
    np.testing.assert_array_equal(np.isfinite(predicted), np.isfinite(log1))
    finite = np.isfinite(predicted)
    log_error = np.max(np.abs(predicted[finite] - log1[finite]))
    np.testing.assert_allclose([covariance_error, beta_error, log_error], 0., atol=1.e-8)
    return dict(components=len(predicted), finite_log_weights=int(finite.sum()),
                max_covariance_error=covariance_error, max_coefficient_mean_error=beta_error,
                max_log_weight_error=log_error, log_evidence_ratio=ratio,
                total_variation=.5*np.sum(abs(old.weights-new.weights)),
                normalized_ceiling_km3=moment_ceiling(new, log1, domain),
                normalized_laws_archive_weights=wedge_bound(new, log0, domain),
                archive_laws_normalized_weights=wedge_bound(old, log1, domain),
                normalized_laws_normalized_weights=wedge_bound(new, log1, domain))


def envelope_checks(original, data, domain):
    """Evaluate corrected whole-disk ceilings one posterior at a time."""
    check = normalization_check(original, condition_all(data, domain, NORMALIZED_TRANSPORT), domain)
    check["tapered_ceiling_km3"] = moment_ceiling(*condition_all(data, domain, TAPERED_ADVECTION), domain)
    return check


def exchange_rows(weights, components, domain):
    """Cross weights and component laws on the common pre-screen index."""
    thresholds = {"1e4": 1.e4, "1e6": 1.e6, "planet": 4*np.pi/3 * domain.authalic_radius_km**3}
    for (law_mode, rule), table in components.items():
        for weight_mode, logw in weights.items():
            diagnostic = summarize(table.assign(weight=np.exp(logw)), thresholds)
            checked = np.exp(logsumexp(logw + np.log(table.expected_km3)))
            np.testing.assert_allclose(diagnostic["expectation_km3"], checked, rtol=1.e-11)
            yield dict(conditional_law=law_mode, weight_source=weight_mode, radial_order=rule[0],
                       bearings=rule[1], phase=rule[2], **diagnostic)


def audit(data, domain, edges, reference, mode, *, rules=RULES, exchange=None):
    full, logw = condition_all(data, domain, mode)
    keep = retained(full.weights)
    mass = full.weights[keep].sum()
    if mode == CROSSWIND_POLAR:
        np.testing.assert_allclose(np.sort(full.weights[keep]/mass), np.sort(reference.weights),
                                   rtol=2.e-8, atol=0.)
    thresholds = {"1e4": 1.e4, "1e6": 1.e6, "planet": 4*np.pi/3 * domain.authalic_radius_km**3}
    for rule in rules:
        table = tangent(full, domain, edges, rule)
        if exchange is not None:
            weights, components = exchange
            weights[mode] = logw
            components[mode, rule] = table[["at_mean_km3", "log_tangent_sd", "expected_km3"]].copy()
        expectation = np.exp(logsumexp(logw + np.log(table.expected_km3)))
        np.testing.assert_allclose(np.dot(full.weights, table.expected_km3), expectation, rtol=1.e-11)
        for label, part in (("full", table), ("retained", table.loc[keep])):
            weight = part.weight.sum()
            normalized = part.assign(weight=part.weight/weight)
            dominant = normalized.iloc[np.argmax(normalized.weight * normalized.expected_km3)]
            yield dict(mode=mode, radial_order=rule[0], bearings=rule[1], phase=rule[2],
                       population=label, components=len(part), posterior_mass=weight,
                       dominant_scale_km=dominant.scale_km, dominant_reach_km=dominant.reach_km,
                       dominant_eccentricity=dominant.eccentricity,
                       dominant_bearing_deg=dominant.bearing_deg, dominant_weight=dominant.weight,
                       dominant_contribution_km3=dominant.weight*dominant.expected_km3,
                       **summarize(normalized, thresholds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wedge-only", action="store_true", help="Run only mesh-independent checks")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(point_surveys(args.root)).to_csv(args.output / "point-wedges.csv", index=False,
                                                  float_format="%.12g")
    record = cases(args.root)["mocho-enco"]
    data, meta = audited_data(record["path"])
    reference, domain, edges, report, _ = archived(record["folder"])
    if report["input_sha256"] != meta["input_sha256"] or reference.continuation.mode != CROSSWIND_POLAR:
        raise ValueError("Expected the archived all-bearing Enco packet")
    full, logw = condition_all(data, domain, CROSSWIND_POLAR)
    wedge = wedge_bound(full, logw, domain)
    wedge["input_sha256"] = meta["input_sha256"]
    (args.output / "wedge.json").write_text(json.dumps(wedge, indent=2, allow_nan=False) + "\n")
    check = envelope_checks((full, logw), data, domain)
    (args.output / "normalization.json").write_text(json.dumps(check, indent=2, allow_nan=False) + "\n")
    del full, logw
    if args.wedge_only:
        return
    exchange = ({}, {})
    rows = []
    for mode in (CROSSWIND_POLAR, NORMALIZED_TRANSPORT, TAPERED_ADVECTION):
        for row in audit(data, domain, edges, reference, mode, exchange=exchange):
            print(row, flush=True)
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.output / "enco-screen.csv", index=False, float_format="%.12g")
    pd.DataFrame(exchange_rows(*exchange, domain)).to_csv(
        args.output / "enco-exchange.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
