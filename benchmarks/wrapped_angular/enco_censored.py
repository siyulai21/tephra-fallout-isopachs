"""Full-prior volume bounds for point and censored bed surveys.

Follow the pre-computation design in comparisons/wrapped-angular-covariance/
enco-censored/design.md. No bounded row becomes a point observation in a fit.
The finite interior box exists only inside a Jensen lower bound.
"""

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import erf, log_ndtr, logsumexp

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, LOCAL_DIRECTION, NORMALIZED_TRANSPORT, TAPERED_ADVECTION,
    NOISES, SCALES, SHAPES, Continuation, basis, local_kernel, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES
from .enco_screen import residual_norm
from .enco_tail import archived, cases


CASES = (
    "mocho-pirehueico", "sakurajima-bunmei", "hudson-1991", "askja-1875",
    "sakurajima-satsuma", "mocho-huilo", "mocho-neltume", "sakurajima-anei",
)
CONTROLS = ("mocho-enco", "vesuvius-pollena-472")
CANDIDATES = (NORMALIZED_TRANSPORT, TAPERED_ADVECTION)
HALF_ANGLE = np.deg2rad(.5)
RADII = np.arange(100., 1251., 50.)


@dataclass
class Box:
    centre: np.ndarray
    width: np.ndarray
    z: np.ndarray
    log_floor: np.ndarray
    log_ceiling: np.ndarray


def marginal_log_mass(mu, sd, lo, hi):
    """Stable log probability of one upper or interval event per column."""
    a, b = (lo-mu)/sd, (hi-mu)/sd
    left, right = np.where(a > 0., -b, a), np.where(a > 0., -a, b)
    log_right = log_ndtr(right)
    difference = log_ndtr(left)-log_right
    if np.any(difference >= 0.):
        raise ArithmeticError("Interval too narrow for stable marginal mass")
    return log_right + np.log(-np.expm1(difference))


def interior_width(centre, width, lo, hi):
    """Round an escaped edge inward and reject unrepresentable intervals."""
    width = np.minimum(width, 2.*np.minimum(centre-lo, hi-centre))
    # An outward-rounded difference such as hi-centre can make the
    # reconstructed edge exceed hi. Shorten only the failing sides by
    # one representable width step, without changing the event thresholds.
    escaped = (centre-width/2. < lo) | (centre+width/2. > hi)
    if escaped.any():
        width[escaped] = np.nextafter(width[escaped], 0.)
    if not ((width > 0.) & (centre-width/2. >= lo) & (centre+width/2. <= hi)).all():
        raise ArithmeticError("Box escaped the event or collapsed at machine precision")
    return width


def event_box(mu, chol, lo, hi):
    """Component-specific finite boxes and bounds on the *joint* event probability."""
    n = mu.shape[1]
    if (chol.shape != (n, n) or lo.shape != (n,) or hi.shape != (n,)
            or not np.all(lo < hi) or not np.isfinite(hi).all()
            or not np.isfinite(mu).all() or not (np.diag(chol) > 0.).all()):
        raise ValueError("Expected a positive Gaussian factor and ordered event bounds")
    if not n:
        return Box(mu, mu, mu, np.zeros(len(mu)), np.zeros(len(mu)))
    inv = solve_triangular(chol, np.eye(n), lower=True)
    precision = np.sum(inv**2, axis=0)
    tau = 1./np.sqrt(precision)
    distance = np.abs(mu-np.clip(mu, lo, hi))
    width = np.minimum(hi-lo, np.sqrt(12.)*tau/(1.+distance/tau))
    centre = np.clip(mu, lo+width/2., hi-width/2.)
    width = interior_width(centre, width, lo, hi)
    z = solve_triangular(chol, (centre-mu).T, lower=True).T
    scale = np.diag(chol)
    floor = (np.sum(np.log(width/(np.sqrt(2.*np.pi)*scale)), axis=1)
             - .5*np.sum(z*z, axis=1) - (width**2) @ precision / 24.)
    marginal = marginal_log_mass(mu, np.linalg.norm(chol, axis=1), lo, hi)
    # Conditional variance given preceding events' *values*, not just their bounds.
    uniform = np.log(erf((hi-lo)/(2.*np.sqrt(2.)*scale))).sum()
    ceiling = np.minimum(uniform, marginal.min(axis=1))
    if not (np.isfinite(floor).all() and np.isfinite(ceiling).all()
            and (floor <= ceiling+1.e-10).all() and (ceiling <= 1.e-12).all()):
        raise ArithmeticError("Inconsistent Gaussian event bounds")
    return Box(centre, width, z, floor, ceiling)


def sector_volume(scale, n_shapes, continuation, domain):
    """Log transport-only volume floors over the reference and disjoint sectors."""
    bands = RADII[RADII >= continuation.inner_radius_km]
    if (len(bands) < 2 or continuation.inner_radius_km > 800. or
            bands[-1] >= min(2.*6371.007180918, domain.rho_max)):
        raise ValueError("Expected exterior sectors inside the authalic disk")
    r0, r1 = np.r_[800., bands[:-1]], np.r_[900., bands[1:]]
    reach, e, _ = np.asarray(SHAPES)[np.arange(n_shapes) % len(SHAPES)].T
    reach, e = reach[:, None], e[:, None]
    alpha = 1./(reach*(1.-e))
    q0, q1 = np.hypot(scale, r0), np.hypot(scale, r1)
    axis = np.cos(HALF_ANGLE)*np.sqrt(1.-(r1/(2.*6371.007180918))**2)
    worst = np.maximum(q0-scale-e*r0*axis, q1-scale-e*r1*axis)
    exponent = -alpha*worst
    if continuation.mode == NORMALIZED_TRANSPORT:
        exponent -= alpha*scale*(1.-np.sqrt(1.-e**2))
    elif continuation.mode == TAPERED_ADVECTION:
        # The positive factors (q-s) and (1-e*d/q) have separate upper bounds.
        exponent = -alpha*(q1-scale)*(1.-e*r0*axis/q0)
    elif continuation.mode not in (CROSSWIND_POLAR, LOCAL_DIRECTION):
        raise ValueError("Unsupported transport law")
    deflection = 1.-axis*r0/q0
    spread = e/(1.-e)*(1.-scale/q1)
    area = (r1**2-r0**2)*HALF_ANGLE
    logv = (np.log(1.e-3*area)+np.log1p(alpha*q0)-np.log1p(alpha*scale)
            -3.*np.log(q1/scale)+exponent-3.*np.log1p(spread*deflection)
            -3.*np.log1p(spread*(scale/q0)*(deflection/2.)**3))
    return logv[:, 0], logsumexp(logv[:, 1:], axis=1)


def components(data, domain, mode, *, scales=SCALES, noises=NOISES,
               geometries=GEOMETRIES, archives=ARCHIVES):
    """Evaluate all shapes in a covariance group with a single joint Cholesky factor."""
    if np.any(data.lower_censored & ~data.interval):
        raise ValueError("The archive treats reported lower minima as points")
    axis = domain.axis_scale
    continuation = Continuation.from_training(mode, data.xy, axis)
    d = data.canonical()
    d = d.subset(np.r_[np.flatnonzero(~d.censored), np.flatnonzero(d.censored)])
    n = int((~d.censored).sum())
    if not n:
        raise ValueError("The fixed survey design requires point observations")
    lo = np.where(d.interval[n:], d.log_value[n:], -np.inf)
    hi = np.where(d.interval[n:], d.interval_log_upper[n:], d.log_value[n:])
    xy = d.xy * [1./axis, axis]
    local = {r: local_kernel(xy, xy, r) for f, r, _ in archives if f}
    for scale in scales:
        m = transported_mean(d.xy, axis, scale, continuation)
        single, disjoint = sector_volume(scale, len(m), continuation, domain)
        for amplitude, power in geometries:
            design = (scale, amplitude, power)
            b = basis(d.xy, axis, *design, "wrapped", continuation)
            norm = residual_norm(design, continuation.support)
            kernel = b @ b.T
            for noise, (fraction, length, prior) in product(noises, archives):
                k = kernel + np.diag(d.log_sd**2 + (1.-fraction)*noise**2 + 1.e-9)
                if fraction:
                    k += fraction*noise**2*local[length]
                chol = np.linalg.cholesky(k)
                first = chol[:n, :n]
                z = solve_triangular(first, (d.log_value[:n]-m[:, :n]).T, lower=True).T
                loga = (continuation.log_shape_prior+np.log(prior)-np.log(np.diag(first)).sum()
                        -.5*np.sum(z*z, axis=1))
                projected = solve_triangular(chol, b, lower=True)
                beta = z @ projected[:n]
                ceiling = np.full(len(z), np.nan)
                if mode in CANDIDATES:
                    # E[V 1_A | points] <= E[V | points] with geometry held fixed.
                    col = -(projected[:n].T @ projected[:n, 0])
                    col[0] += 1.
                    correction = (4.*beta[:, 0]+8.*col[0]+.5*norm**2
                                  +norm*np.linalg.norm(beta[:, 1:]+4.*col[1:], axis=1))
                    ceiling = np.log(1.e-3*np.pi*scale**2*np.log1p((domain.rho_max/scale)**2))+correction
                mu = m[:, n:]+z @ chol[n:, :n].T
                box = event_box(mu, chol[n:, n:], lo, hi)
                beta += box.z @ projected[n:]
                floor = 4.*beta[:, 0]-norm*np.linalg.norm(beta[:, 1:], axis=1)
                yield np.column_stack((loga, box.log_floor, box.log_ceiling,
                                       single+floor, disjoint+floor, ceiling,
                                       np.full(len(z), scale), np.arange(len(z))))


def bounds(data, domain, mode, **settings):
    a, lower, upper, single, bands, ceiling, scale, shape = np.vstack(
        list(components(data, domain, mode, **settings))).T
    total = logsumexp(a)
    low, high = logsumexp(a+lower)-total, logsumexp(a+upper)-total
    a -= total
    result = dict(mode=mode, components=len(a), log_event_floor=low, log_event_ceiling=high,
                  underflowed_point_weights=int((np.exp(a) == 0.).sum()))
    for label, volume in (("reference", single), ("bands", bands)):
        contribution = a + lower + volume - high
        log_value = logsumexp(contribution)
        result[f"{label}_log_floor_km3"] = log_value
        result[f"{label}_floor_km3"] = np.exp(log_value)
    if mode in CANDIDATES:
        ceiling_log = logsumexp(a+ceiling)-low
        result.update(log_ceiling_km3=ceiling_log, ceiling_km3=np.exp(ceiling_log))
    index = np.argmax(contribution)
    reach, e, angle = SHAPES[int(shape[index]) % len(SHAPES)]
    return dict(**result, largest_band_term_log_km3=contribution[index], scale_km=scale[index],
                reach_km=reach, eccentricity=e, bearing_deg=np.rad2deg(angle))


def shared_positions(data):
    """Retain accepted row numbers, including any event and point overlaps."""
    _, labels, counts = np.unique(data.xy, axis=0, return_inverse=True, return_counts=True)
    result = []
    for j in np.flatnonzero(counts > 1):
        rows = np.flatnonzero(labels == j)
        signatures = {(float(data.log_value[k]), float(data.log_sd[k]), bool(data.censored[k]),
                       float(data.interval_log_upper[k]) if data.interval[k] else None) for k in rows}
        result.append(dict(rows=data.row_ids[rows].tolist(),
                           bounds=data.row_ids[rows[data.censored[rows]]].tolist(),
                           repeated_numeric_row=len(signatures) != len(rows)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--alternatives", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = cases(args.root)
    rows, positions = [], {}
    for slug in args.case or CASES+CONTROLS:
        record = records[slug]
        data, meta = audited_data(record["path"])
        field, domain, _, report, _ = archived(record["folder"])
        if meta["input_sha256"] != report["input_sha256"] or meta["vent_lonlat"] != report["vent_lonlat"]:
            raise ValueError(f"Archive input mismatch at {slug}")
        np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
        positions[slug] = shared_positions(data)
        for mode in (field.continuation.mode, *(CANDIDATES if args.alternatives else ())):
            result = bounds(data, domain, mode)
            rows.append(dict(slug=slug, input_sha256=meta["input_sha256"], rows=len(data.xy),
                             intervals=int(data.interval.sum()), upper_only=int((data.censored & ~data.interval).sum()),
                             minima_as_points=int(data.reported_minimum.sum()),
                             shared_coordinates=len(positions[slug]), **result))
            print(slug, mode, result["bands_floor_km3"], flush=True)
            pd.DataFrame(rows).to_csv(args.output / "bounded-surveys.csv", index=False, float_format="%.12g")
            (args.output / "shared-positions.json").write_text(json.dumps(positions, indent=2)+"\n")


if __name__ == "__main__":
    main()
