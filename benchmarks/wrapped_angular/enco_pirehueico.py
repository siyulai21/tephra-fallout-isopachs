"""Locate expected-volume contributions across the two screens and sampling.

The immutable development protocol is enco-tilt/pirehueico-design.md. All
reported bounds condition on the original full set of accepted observations.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, roots_legendre

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.field import RegionalField
from src.empirical_isopach.models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, SHAPES, basis, local_kernel, transported_mean,
)
from .enco_censored import event_box
from .enco_ep import plan, posterior
from .enco_tail import archived, cases
from .enco_tilt import grouped, make_sectors, sector_terms
from .gaussian_box import box_bounds

SLUG = "mocho-pirehueico"
INPUT = "a10cf3001625487a3dab491529de915a306113fa60100ba98009aede76554ce4"
LABELS = ("first-screen", "weight-floor", "no-draw", "sampled")
CELLS = 256


def rectangular_log_mass(means, covariance, lo, hi, order):
    """Positive product integration of a trivariate Gaussian on a finite box."""
    if (order < 2 or not np.isfinite(lo).all() or not np.isfinite(hi).all()
            or not np.all(hi > lo) or len(lo) != 3 or covariance.shape != (3, 3)):
        raise ValueError("Expected three finite, positive-width intervals")
    nodes, weights = roots_legendre(order)
    points = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 3)
    half = (hi-lo)*.5
    nodes = points*half
    weight = np.einsum("i,j,k->ijk", weights, weights, weights).ravel()
    log_weight = np.log(weight) + np.log(half).sum()
    chol = np.linalg.cholesky(covariance)
    reference = np.linalg.solve(chol, (means-(lo+half)).T).T
    delta = np.linalg.solve(chol, nodes.T).T
    # Expand ||reference-delta||² to keep a bounded, two-dimensional workspace.
    logw = log_weight - .5*np.sum(delta**2, axis=1)
    logw -= 1.5*np.log(2.*np.pi)+np.log(chol.diagonal()).sum()
    result = np.empty(len(means))
    step = max(1, 1_000_000//len(delta))
    for start in range(0, len(means), step):
        block = reference[start:start+step]
        values = logsumexp(block @ delta.T + logw, axis=1)
        result[start:start+step] = values-.5*np.sum(block**2, axis=1)
    return result


def joint_masses(g, gid=None, audit=None):
    """Check both orders against crossed finite-box and centered-tangent bounds."""
    box = event_box(g.mu, g.H, g.lo, g.hi)
    S = g.H @ g.H.T
    low, high = box_bounds(g.lo, g.hi, g.mu[None], S[None])
    lower = np.maximum(box.log_floor, low[0])
    upper = np.minimum(box.log_ceiling, high[0])
    if (lower > upper+1.e-9).any():
        raise ArithmeticError("The event probability bounds cross")
    q4, q8 = (rectangular_log_mass(g.mu, S, g.lo, g.hi, n) for n in (4, 8))
    violation = np.maximum(lower-q8, q8-upper)
    failed = np.flatnonzero(violation > 1.e-8)
    checked = q8.copy()
    if len(failed):
        # Extremely distant beds concentrate almost all probability in a
        # narrow boundary layer. Keep both failed orders in the receipt.
        q48, q64 = (rectangular_log_mass(g.mu[failed], S, g.lo, g.hi, n) for n in (48, 64))
        if np.any(abs(q48-q64) > 1.e-7):
            raise ArithmeticError("The direct tail integral still changes materially at order 64")
        checked[failed] = q64
        if audit is not None:
            for j, i in enumerate(failed):
                audit.append(dict(group=gid, shape=i, loga=g.loga[i], lower=lower[i], upper=upper[i],
                                  order4=q4[i], order8=q8[i], order48=q48[j], order64=q64[j]))
    final = np.maximum(lower-checked, checked-upper)
    if np.any(final > 1.e-8):
        raise ArithmeticError("The refined probability escaped its analytic enclosure")
    values = np.column_stack((box.log_ceiling, lower, upper, q4, q8, checked))
    return g.loga[:, None]+values, final.max(initial=0.)


def partition(work, fitted, source):
    """Label all full-prior combinations using absolute group and shape indices."""
    shape = (len(work.groups), len(work.continuation.log_shape_prior))
    category = np.zeros(shape, dtype=np.int8)
    category[tuple(work.selected.T)] = 1
    retained = np.asarray([part[:2] for part in source.parts])
    if not np.all(category[tuple(retained.T)] == 1):
        raise ValueError("Unknown retained shape")
    category[tuple(retained.T)] = 2
    draws = np.zeros(shape, dtype=int)
    np.add.at(draws, tuple(np.asarray([part[:2] for part in fitted.parts]).T), 1)
    if not (category[draws > 0] == 2).all():
        raise ValueError("Sampled shape did not pass both screens")
    category[draws > 0] = 3
    return category, draws


def verify(work, field, report):
    """Preserve all discrete identities when using the tested simultaneous proposal."""
    fitted, source = posterior(work, return_source=True)
    if (fitted.detail["refined"] != report["fit"]["refined"]
            or fitted.detail["retained"] != report["fit"]["retained"]):
        raise ValueError("Archive screen sizes changed")
    current = RegionalField.from_fit(fitted)
    if current.continuation != field.continuation:
        raise ValueError("Original directional support did not reproduce")
    np.testing.assert_allclose(field.weights, current.weights, atol=1.e-12, rtol=1.e-10)
    max_beta = 0.
    for a, b in zip(field.groups, current.groups, strict=True):
        if a.design != b.design:
            raise ValueError("Changed group order")
        np.testing.assert_array_equal(a.index, b.index)
        np.testing.assert_array_equal(a.shape, b.shape)
        np.testing.assert_allclose(a.beta, b.beta, atol=1.e-9, rtol=1.e-9)
        np.testing.assert_allclose(a.covariance, b.covariance, atol=1.e-10, rtol=1.e-10)
        max_beta = max(max_beta, np.max(np.abs(a.beta-b.beta)))
    category, draws = partition(work, fitted, source)
    return category, draws, dict(
        refined=len(work.selected), retained=len(source.parts), assignments=int(draws.sum()),
        max_beta_error=float(max_beta),
        weight_total_variation=float(.5*np.sum(np.abs(field.weights-current.weights))),
        assignment_hash=sha256(np.asarray([t[:2] for t in fitted.parts], dtype="<i8").tobytes()).hexdigest(),
    )


def independent_lead(work, gid, i, sector, order):
    """Reconstruct the leading component by Schur conditioning and direct integration.

    Use the full original survey geometry in the prior and transport mean.
    The point block is only a statistical partition of those same observations.
    """
    d = work.data
    point, bound = ~d.censored, d.censored
    g = work.groups[gid]
    cont, axis = work.continuation, work.axis
    design = g.scale, g.amplitude, g.power
    B = basis(d.xy, axis, *design, "wrapped", cont)
    m = transported_mean(d.xy, axis, g.scale, cont)[i]
    K = B @ B.T + np.diag(g.independent**2+d.log_sd**2+1.e-9)
    xy = d.xy*[1./axis, axis]
    if g.fraction:
        K += g.fraction*g.noise**2*local_kernel(xy, xy, g.length)
    E, X = K[np.ix_(point, point)], K[np.ix_(bound, point)]
    conditional = np.linalg.solve(E, X.T).T
    event_cov = K[np.ix_(bound, bound)]-conditional @ X.T
    event_cov = .5*(event_cov+event_cov.T)
    y = d.log_value[point]-m[point]
    gamma = np.linalg.solve(E, y)
    b = B[point].T @ gamma
    C = np.eye(B.shape[1])-B[point].T @ np.linalg.solve(E, B[point])
    cross = B[bound]-conditional @ B[point]
    mu = m[bound]+conditional @ y
    loga = -.5*(np.linalg.slogdet(E)[1]+y @ gamma)+np.log(g.prior)+cont.log_shape_prior[i]
    # Product quadrature in radius and bearing, normalized by the exact area.
    node, weight = roots_legendre(order)
    bearing = SHAPES[i % len(SHAPES)][2]
    half = .5*(sector.end-sector.start)
    r = sector.start+(node+1.)*half
    a = bearing+node*sector.half
    weights = (half*sector.half/sector.area)*np.outer(r*weight, weight).ravel()
    np.testing.assert_allclose(weights.sum(), 1., rtol=0., atol=1.e-13)
    probe = np.column_stack(((r[:, None]*np.sin(a)*axis).ravel(), (r[:, None]*np.cos(a)/axis).ravel()))
    c = weights @ basis(probe, axis, *design, "wrapped", cont)
    mean = transported_mean(probe, axis, g.scale, cont)[i] @ weights
    shifted = mu+cross @ c
    logprob = rectangular_log_mass(shifted[None], event_cov, d.log_value[bound],
                                  d.interval_log_upper[bound], order)[0]
    return loga+np.log(sector.area*1.e-5)+mean+c @ b+.5*c @ C @ c+logprob


def summarize(category, draws, logs, peaks, work):
    """Bound the posterior mass of each subset using both sides of the partition."""
    totals = logsumexp(logs.reshape(-1, logs.shape[-1]), axis=0)
    original, lower, upper, q4, q8, refined, volume = totals
    rows = []
    for label, name in enumerate(LABELS):
        mask = category == label
        if not np.any(mask):
            raise ValueError(f"No labels for {name}")
        values = logsumexp(logs[mask], axis=0)
        rest = logsumexp(logs[~mask], axis=0)
        mass_lower = np.exp(values[1]-np.logaddexp(values[1], rest[2]))
        mass_upper = np.exp(values[2]-np.logaddexp(values[2], rest[1]))
        coarse, fine, checked = np.exp(values[3]-q4), np.exp(values[4]-q8), np.exp(values[5]-refined)
        if (not mass_lower-1.e-12 <= checked <= mass_upper+1.e-12
                or abs(coarse/fine-1.) > .001 or abs(fine/checked-1.) > .001):
            raise ArithmeticError(f"Quadrature did not confirm posterior mass bounds for {name}")
        term, gid, i, sector = peaks[label]
        direct = [independent_lead(work, gid, i, sector, n) for n in (12, 24)]
        if abs(direct[1]-direct[0]) > 1.e-5 or min(direct) < term-1.e-8:
            raise ArithmeticError(f"Direct check failed for leading sector of {name}")
        reach, e, angle = SHAPES[i % len(SHAPES)]
        row = dict(category=name, components=mask.sum(), draws=draws[mask].sum(),
                   mass_lower=mass_lower, mass_order4=coarse, mass_order8=fine, mass_refined=checked,
                   mass_upper=mass_upper, initial_floor_km3=np.exp(values[6]-original),
                   tighter_floor_km3=np.exp(values[6]-upper),
                   lead_group=gid, lead_shape=i, scale_km=work.groups[gid].scale, reach_km=reach,
                   eccentricity=e, bearing_deg=np.rad2deg(angle), **vars(sector),
                   lead_floor_km3=np.exp(term-upper), lead_order12_km3=np.exp(direct[0]-upper),
                   lead_order24_km3=np.exp(direct[1]-upper))
        rows.append(row)
    detail = dict(initial_floor_km3=float(np.exp(volume-original)),
                  tighter_floor_km3=float(np.exp(volume-upper)),
                  log_evidence_range=float(upper-lower), log_evidence_shift=float(upper-original),
                  quadrature_log_evidence_difference=float(q8-q4), adjusted_log_evidence_difference=float(refined-q8),
                  max_mass_order_relative_change=float(max(abs(r["mass_order4"]/r["mass_order8"]-1.) for r in rows)))
    return rows, detail


def decompose(data, domain, work, category, draws):
    """Compute the same sector numerators as the original 256-cell comparison."""
    key = None
    logs = np.empty((*category.shape, 7))
    audit = []
    peaks = [None]*len(LABELS)
    max_crossing = 0.
    count = 0
    for gid, g in enumerate(grouped(data, domain, work.continuation)):
        group = work.groups[gid]
        if (group.scale, group.amplitude, group.power) != g.design:
            raise ValueError("Covariance order differs from the source screen")
        if g.design != key:
            sectors = make_sectors(g.design, work.continuation, domain, CELLS)
            key = g.design
        # Check the order of local scatter models as well as the basis design.
        d = work.data
        p, a = ~d.censored, d.censored
        k = group.gram + np.diag(group.independent**2+d.log_sd**2+1.e-9)
        projection = np.linalg.solve(k[np.ix_(p, p)], k[np.ix_(p, a)])
        mu = group.mean[:, a] + (d.log_value[p]-group.mean[:, p]) @ projection
        covariance = k[np.ix_(a, a)] - k[np.ix_(a, p)] @ projection
        np.testing.assert_allclose(g.mu, mu, rtol=1.e-9, atol=1.e-9)
        np.testing.assert_allclose(g.H @ g.H.T, covariance, rtol=1.e-9, atol=1.e-9)
        observed, crossing = joint_masses(g, gid, audit)
        max_crossing = max(max_crossing, crossing)
        sectors_log, _, _ = sector_terms(g, sectors)
        shape = (-1, sectors.widths, len(g.loga))
        contribution = logsumexp(sectors_log.reshape(shape).max(axis=1), axis=0)
        logs[gid] = np.column_stack((observed, contribution))
        for label in np.unique(category[gid]):
            kept = np.flatnonzero(category[gid] == label)
            values = sectors_log[:, kept]
            r, j = np.unravel_index(np.argmax(values), values.shape)
            if peaks[label] is None or peaks[label][0] < values[r, j]:
                peaks[label] = values[r, j], gid, kept[j], sectors.regions[r]
        count += 1
    if count != len(work.groups):
        raise ValueError("Incomplete prior")
    rows, detail = summarize(category, draws, logs, peaks, work)
    return rows, dict(**detail, max_log_crossing=max_crossing, refined_integrals=len(audit)), audit


def run(root, prior):
    record = cases(root)[SLUG]
    data, meta = audited_data(record["path"])
    field, domain, _, report, _ = archived(record["folder"])
    if (report["input_sha256"] != INPUT or meta["input_sha256"] != INPUT
            or meta["vent_lonlat"] != report["vent_lonlat"] or field.continuation.mode != CROSSWIND_POLAR
            or data.interval.sum() != 3 or data.censored.sum() != 3 or data.reported_minimum.sum() != 1):
        raise ValueError("The three-interval Pirehueico edition is required")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    work = plan(data, domain.vent_latitude, CROSSWIND_POLAR)
    category, draws, check = verify(work, field, report)
    print("Identities verified", check, flush=True)
    rows, detail, audit = decompose(data, domain, work, category, draws)
    base = pd.read_csv(prior).set_index("cells").loc[CELLS]
    if base.slug != SLUG or base["mode"] != CROSSWIND_POLAR or base.input_sha256 != INPUT:
        raise ValueError("Inconsistent prior receipt")
    np.testing.assert_allclose(detail["initial_floor_km3"], base.best_floor_km3, rtol=1.e-9)
    return rows, dict(slug=SLUG, input_sha256=INPUT,
                      posterior_sha256=report["artifacts_sha256"]["posterior.npz"], **check, **detail), audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, result, audit = run(args.root, args.prior)
    pd.DataFrame(rows).to_csv(args.output / "pirehueico-subsets.csv", index=False, float_format="%.12g")
    if audit:
        pd.DataFrame(audit).to_csv(args.output / "pirehueico-refinement.csv", index=False, float_format="%.16g")
    (args.output / "pirehueico-checks.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result)


if __name__ == "__main__":
    main()
