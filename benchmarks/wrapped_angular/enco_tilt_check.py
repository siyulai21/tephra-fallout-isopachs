"""Independently check the largest registered sector terms, without fitting a posterior.

Condition the Gaussian vector of log readings and sector means directly by a
Schur complement. Integrate the original (untilted) conditional field moment
over the finite box selected by the calculation under review. In up to three
dimensions a second check integrates the same expression by positive quadrature.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, roots_legendre

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.geometry import (
    NOISES, SCALES, SHAPES, Continuation, basis, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES
from .calibration_events import candidate_groups, gaussian_block
from .enco_censored import CASES, CONTROLS
from .enco_tail import archived, cases
from .sector_probability import ANGLE_INDEX, Sector, mean_basis, mean_transport_floor

GROUPS = tuple(product(SCALES, GEOMETRIES, NOISES, ARCHIVES))
ORDERS = (16, 32, 48, 64)


def area_means(sector, shape, design, axis, continuation, order):
    """Evaluate the production geometry directly in radius and absolute bearing."""
    nodes, weights = roots_legendre(order)
    bearing = SHAPES[shape % len(SHAPES)][2]
    angle = bearing+sector.half*nodes
    half = .5*(sector.end-sector.start)
    r = sector.start+half*(nodes+1.)
    mass = (sector.half*half/sector.area)*np.outer(r*weights, weights).ravel()
    np.testing.assert_allclose(mass.sum(), 1., atol=1.e-13, rtol=0.)
    xy = np.column_stack(((r[:, None]*np.sin(angle)*axis).ravel(), (r[:, None]*np.cos(angle)/axis).ravel()))
    w = mass @ basis(xy, axis, *design, "wrapped", continuation)
    m = mass @ transported_mean(xy, axis, design[0], continuation)[shape]
    return w, m


def conditional(data, mean, covariance, B, centre, w, transport):
    """Jointly condition the event log readings, centre projection and true sector average."""
    rows = np.stack((centre, w))
    cross = B @ rows.T
    K = np.block([[covariance, cross], [cross.T, rows @ rows.T]])
    mu = np.r_[mean, 0., transport]
    known = np.flatnonzero(~data.censored)
    unknown = np.r_[np.flatnonzero(data.censored), len(mean), len(mean)+1]
    target = K[np.ix_(known, unknown)]
    point = K[np.ix_(known, known)]
    gain = np.linalg.solve(point, target)
    value = mu[unknown] + (data.log_value[known]-mean[known]) @ gain
    remaining = K[np.ix_(unknown, unknown)] - target.T @ gain
    return value, .5*(remaining+remaining.T)


def original_box(shifted, precision, lo, hi):
    """Reconstruct the inscribed box without whitening the event coordinates."""
    dist = np.maximum(0., np.maximum(lo-shifted, shifted-hi))
    precision_sd = np.sqrt(np.diag(precision))
    width = np.minimum(hi-lo, np.sqrt(12.)/(precision_sd*(1.+dist*precision_sd)))
    centre = np.minimum(hi-.5*width, np.maximum(lo+.5*width, shifted))
    half = np.minimum(.5*width, np.minimum(centre-lo, hi-centre))
    half = np.nextafter(half, 0.)
    if not ((half > 0.) & (centre-half >= lo) & (centre+half <= hi)).all():
        raise ArithmeticError("Could not reconstruct an interior box")
    return centre, half


def direct(value, covariance, lo, hi, order):
    """Bound the untilted conditional integral by Jensen and check it by quadrature."""
    k = len(lo)
    if not k:
        total = value[-1]+.5*covariance[-1, -1]
        return total, total
    cov = covariance[:k, :k]
    inv = np.linalg.inv(cov)
    sign, logdet = np.linalg.slogdet(cov)
    if sign != 1:
        raise ArithmeticError("Nonpositive conditional covariance determinant")
    centre, half = original_box(value[:k]+covariance[:k, -2], inv, lo, hi)
    regression = inv @ covariance[:k, -1]
    variance = covariance[-1, -1]-covariance[:k, -1] @ regression
    if variance < 0.:
        raise ArithmeticError("Negative conditional log-field variance")
    # log integrand at u minus log f_{u|points}(u) is the conditional
    # lognormal moment at the actual basis average. No tilt enters this step.
    offset = value[-1]+.5*(variance-k*np.log(2.*np.pi)-logdet)
    shift = centre-value[:k]
    area = np.log(2.*half).sum()
    density = shift @ inv @ shift + np.diag(inv) @ (half*half)/3.
    jensen = area + offset + shift @ regression - .5*density
    if k > 3:
        return jensen, None
    nodes, weights = roots_legendre(order)
    index = np.indices((order,)*k).reshape(k, -1).T
    y = shift+nodes[index]*half
    logw = np.log(weights[index]*half).sum(axis=1)
    terms = offset + y @ regression - .5*np.sum((y @ inv)*y, axis=1)
    quadrature = logsumexp(terms+logw)
    return jensen, quadrature


def recheck(row, data, axis, continuation, block, log_weight, order):
    """Cross-check one term against its registered normalized log contribution."""
    means, K = block
    scale, (amplitude, power), _, _ = GROUPS[row.group_id]
    if scale != row.scale_km or not 0 <= row.shape_id < len(means):
        raise ValueError("Different shape or scale")
    design = (scale, amplitude, power)
    region = Sector(row.start, row.end, row.half_degrees)
    w, transport = area_means(region, row.shape_id, design, axis, continuation, order)
    centres, widths = mean_basis(region, design, continuation.support, row.cells)
    centre = centres[ANGLE_INDEX[row.shape_id % len(SHAPES)]]
    delta = widths[ANGLE_INDEX[row.shape_id % len(SHAPES)]]
    lower = mean_transport_floor(region, scale, row.cells, continuation.mode)[row.shape_id]
    if np.any(np.abs(w-centre) > delta+1.e-10) or transport < lower-1.e-10:
        raise ArithmeticError("Direct area mean outside its geometric enclosure")
    B = basis(data.xy, axis, *design, "wrapped", continuation)
    value, S = conditional(data, means[row.shape_id], K, B, centre, w, transport)
    x = data.log_value
    lo = np.where(data.interval, x, -np.inf)[data.censored]
    hi = np.where(data.interval, data.interval_log_upper, x)[data.censored]
    jensen, integral = direct(value, S, lo, hi, order)
    contribution = log_weight+np.log(region.area*1.e-5)-row.log_event_ceiling
    return np.array([jensen+contribution] if integral is None else [jensen+contribution, integral+contribution])


def verify(record, mode, rows):
    """A separate factorization recovers the normalized point likelihoods."""
    data, meta = audited_data(record["path"])
    _, domain, _, report, _ = archived(record["folder"])
    if (meta["input_sha256"] != report["input_sha256"] or meta["vent_lonlat"] != report["vent_lonlat"]
            or set(rows.input_sha256) != {meta["input_sha256"]}):
        raise ValueError("Different archived evidence")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    data = data.canonical()
    continuation = Continuation.from_training(mode, data.xy, domain.axis_scale)
    selected = set(rows.group_id)
    blocks, scores = {}, []
    for i, (means, gram, independent, prior, weight, effective) in enumerate(
            candidate_groups(data, meta["vent_lonlat"][1], mode)):
        if effective != mode:
            raise ValueError("Transport mismatch")
        point, _, _, noise = gaussian_block(data, means, gram, independent)
        scores.append(point+prior+np.log(weight))
        if i in selected:
            blocks[i] = (means, gram+np.diag(noise))
    scores = np.stack(scores)
    if scores.size != 225792 or set(blocks) != selected:
        raise ValueError("Incomplete group or shape coverage")
    scores -= logsumexp(scores)
    for r in rows.itertuples():
        point = scores[r.group_id, r.shape_id]
        last = None
        for order in ORDERS:
            values = recheck(r, data, domain.axis_scale, continuation, blocks[r.group_id], point, order)
            gap = values[0]-r.log_contribution
            delta = None if last is None else np.max(np.abs(values-last))
            yield dict(slug=r.slug, mode=r.mode, input_sha256=r.input_sha256, cells=r.cells, events=data.censored.sum(),
                       group_id=r.group_id, shape_id=r.shape_id, order=order, registered_log_term=r.log_contribution,
                       jensen_log_term=values[0], box_log_term=values[1] if len(values) > 1 else None,
                       jensen_log_slack=gap, max_log_change=delta)
            if delta is not None and delta <= 1.e-8 and gap >= -1.e-8 and values[-1] >= values[0]-1.e-8:
                break
            last = values
        else:
            raise ArithmeticError(f"Direct check failed for {r.slug} {mode} {r.cells}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--bounds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = cases(args.root)
    summary = pd.read_csv(args.bounds)
    if len(summary) != 40 or set(summary.slug) != set(CASES+CONTROLS):
        raise ValueError("Expected the full registered cohort")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for (slug, mode), rows in summary.groupby(["slug", "mode"], sort=False):
        try:
            results.extend(verify(records[slug], mode, rows))
        finally:
            pd.DataFrame(results).to_csv(args.output, index=False, float_format="%.15g")
        print(slug, mode, len(results), flush=True)


if __name__ == "__main__":
    main()
