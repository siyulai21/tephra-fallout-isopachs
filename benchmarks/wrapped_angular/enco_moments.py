"""Continuous exceedance bounds using whole-disk moments and Gaussian sectors.

The complete prior, thresholds, sectors and orders were fixed in
comparisons/wrapped-angular-covariance/enco-moments/design.md. Each order
uses one event indicator for the entire field, including joint measurements.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, logsumexp

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.geometry import CROSSWIND_POLAR, Continuation
from .enco_censored import CANDIDATES
from .enco_envelope import CASES, basis_ranges, mesh, posterior_bounds, transport_ceiling
from .enco_tail import archived, cases
from .enco_tilt import grouped
from .sector_probability import (
    ANGLE_INDEX, CANDIDATES as PREVIOUS, Sector, mean_basis, mean_transport_floor,
)

ORDERS = (1., 1.5, 2., 3., 4., 6., 8.)
EXTRA = [(a, b, angle) for a, b in ((12., 60.), (20., 100.)) for angle in (9., 15., 45., 75.)]
CELLS = 4096
EVIDENCE = Path(__file__).resolve().parents[2] / "comparisons/wrapped-angular-covariance"


def thresholds(domain):
    return np.array([100., 1.e4, 1.e6, 4.*np.pi/3.*domain.authalic_radius_km**3])


def validate_covariance(p):
    """The basis allowance assumes a positive contraction in coefficient space."""
    v = p.covariance
    if (v.shape != (p.beta.shape[1],)*2 or not np.isfinite(v).all()
            or np.max(np.abs(v-v.T)) > 1.e-12):
        raise ValueError("Invalid conditional coefficient covariance")
    eigenvalues = np.linalg.eigvalsh(v)
    if eigenvalues[0] < -1.e-12 or eigenvalues[-1] > 1.+1.e-12:
        raise ValueError("Expected conditional covariance between zero and identity")


def log_norms(log_base, c, d, posterior, orders=ORDERS):
    """Upper bounds on log ||V 1_A||_p for all components in a group.

    log_base includes both the cell area in cm-to-km units and the transport
    ceiling. Reuse matrix products over the seven orders. The p=1 sum must
    reproduce the disk expectation despite the different order of operations.
    """
    q = np.asarray(orders)
    if q.ndim != 1 or not q.size or not (np.isfinite(q) & (q >= 1.)).all():
        raise ValueError("Minkowski requires positive finite moment orders >= 1")
    if (c.shape != d.shape or (d < 0.).any()
            or log_base.shape != (len(c), len(posterior.beta))):
        raise ValueError("Mismatched basis bounds and log-cell table")
    p = posterior
    validate_covariance(p)
    projected = c @ p.covariance
    half = (.5*np.sum(projected*c+d*d, axis=1)+np.sum(d*np.abs(projected), axis=1))[:, None]
    linear = c @ p.beta.T
    linear += d @ np.abs(p.beta).T
    linear += log_base
    if len(p.influence):
        v = np.abs(c @ p.influence.T) + d @ np.abs(p.influence).T
        vsum = v.sum(axis=1)[:, None]
        square = (np.sum(v*v, axis=1)/6.)[:, None]
        cross = v @ p.slope.T
    logs = np.empty((len(q), len(p.beta)))
    for k, order in enumerate(q):
        bound = linear + order*half
        if len(p.influence):
            tangent = cross + p.intercept/order
            tangent += order*square
            bound += np.minimum(vsum + p.upper/order, tangent)
        # All cells share the component. Sum in log space before taking
        # the p-th power, retaining the event mass in both bounds.
        largest = bound.max(axis=0)
        bound -= largest
        # Rounding extremely small positive summands *up* avoids slow
        # subnormal exponentiation. In real arithmetic this adds at most
        # (number of cells - 1) exp(-700) times the largest summand.
        np.maximum(bound, -700., out=bound)
        np.exp(bound, out=bound)
        logs[k] = largest + np.log(bound.sum(axis=0))
    if not np.isfinite(logs).all():
        raise ArithmeticError("Nonfinite whole-disk moment")
    return logs


def log_upper_terms(loga, log_event, norms, levels, orders=ORDERS):
    """Sum Markov numerators before and after per-component clipping.

    Each calculation returns one log numerator per threshold. The smallest
    order can differ by threshold and component. No prior weight is screened.
    """
    q, t = np.asarray(orders), np.asarray(levels)
    if (loga.shape != log_event.shape or norms.shape != (len(q), len(loga))
            or t.ndim != 1 or not t.size or not (np.isfinite(t) & (t > 0.)).all()
            or np.any(log_event > 1.e-9)):
        raise ValueError("Invalid joint-event or threshold specification")
    ratio = q[:, None, None]*(norms[:, :, None]-np.log(t))
    raw = logsumexp(loga[:, None]+ratio, axis=1)
    limited = np.minimum(log_event[:, None], ratio)
    clipped = logsumexp(loga[:, None]+limited, axis=1)
    best = logsumexp(loga[:, None]+limited.min(axis=0), axis=0)
    return raw, clipped, best


def upper_bounds(data, domain, mode, level, *, orders=ORDERS, **settings):
    """Use the same complete-disk partition as the registered first moment."""
    continuation = Continuation.from_training(mode, data.xy, domain.axis_scale)
    grid = mesh(domain, continuation.inner_radius_km, level)
    t = thresholds(domain)
    raw, clipped, best, evidence = [], [], [], []
    previous = None
    for g in grouped(data, domain, continuation, **settings):
        if previous is None or previous[0] != g.design[0]:
            base = transport_ceiling(grid, g.design[0], continuation)
            base += np.log(1.e-5*grid.area)[:, None]
        if previous != g.design:
            c, d = basis_ranges(grid, g.design, continuation)
            previous = g.design
        p = posterior_bounds(g)
        norms = log_norms(base, c, d, p, orders)
        uncut, cut, optimal = log_upper_terms(g.loga, p.upper, norms, t, orders)
        raw.append(uncut)
        clipped.append(cut)
        best.append(optimal)
        evidence.append(np.column_stack((g.loga, g.loga+p.lower, g.loga+p.upper)))
    point, lo, hi = logsumexp(np.vstack(evidence), axis=0)
    raw, clipped, best = (logsumexp(np.stack(x), axis=0)-lo for x in (raw, clipped, best))
    if (not lo <= hi+1.e-9 <= point+2.e-9 or (np.diff(raw) > 1.e-9).any()
            or (np.diff(clipped) > 1.e-9).any() or (np.diff(best) > 1.e-9).any()
            or (best > clipped+1.e-9).any() or (clipped > raw+1.e-9).any()):
        raise ArithmeticError("Inconsistent upper bounds or event denominator")
    details = dict(components=sum(map(len, evidence)), cells=len(grid.area),
                   log_event_floor=lo-point, log_event_ceiling=hi-point)
    return details, raw, clipped, best


def log_gaussian_tail(margin, low_sd, high_sd):
    """Log floor for the strict event. A degenerate tie has probability zero."""
    b, lo, hi = np.broadcast_arrays(margin, low_sd, high_sd)
    if not (np.isfinite(b) & np.isfinite(hi) & (lo >= 0.) & (lo <= hi)).all():
        raise ValueError("Invalid margin or standard deviation enclosure")
    sd = np.where(b <= 0., lo, hi)
    z = np.divide(b, sd, out=np.zeros_like(b, dtype=float), where=sd > 0.)
    return np.where(sd > 0., log_ndtr(z), np.where(b > 0., 0., -np.inf))


@dataclass
class Sectors:
    centres: np.ndarray
    widths: np.ndarray
    log_base: np.ndarray
    axes: np.ndarray
    original: int


def make_sectors(design, continuation, domain, cells=CELLS):
    """Validate both lists before using their area-average enclosures."""
    regions = [Sector(*x) for x in PREVIOUS + EXTRA]
    if any(r.start < continuation.inner_radius_km or r.end >= domain.rho_max for r in regions):
        raise ValueError("Sector outside the supported physical annulus")
    bounds = [mean_basis(r, design, continuation.support, cells) for r in regions]
    c, d = (np.stack(x) for x in zip(*bounds, strict=True))
    base = np.array([np.log(r.area*1.e-5) + mean_transport_floor(r, design[0], cells, continuation.mode)
                     for r in regions])
    return Sectors(c, d, base, np.tile(ANGLE_INDEX, 3), len(PREVIOUS))


def sector_log_tails(regions, posterior, levels):
    """Conditional log floors valid for every value in the event rectangle."""
    p = posterior
    validate_covariance(p)
    c, d, axis = regions.centres, regions.widths, regions.axes
    if (len(axis) != len(p.beta) or regions.log_base.shape != (len(c), len(axis))
            or c.shape != d.shape or (d < 0.).any() or not 0 < regions.original <= len(c)
            or (axis < 0).any() or (axis >= c.shape[1]).any()):
        raise ValueError("Invalid sector geometry or component alignment")
    sd = np.sqrt(np.maximum(0., np.sum((c @ p.covariance)*c, axis=-1)))
    # The conditional covariance is <= I by construction. A generic input
    # covariance would require a separate operator norm bound.
    delta = np.linalg.norm(d, axis=-1)+1.e-10
    lower = np.maximum(0., sd-delta)[:, axis]
    upper = (sd+delta)[:, axis]
    margin = regions.log_base.copy()
    for label in range(c.shape[1]):
        use = np.flatnonzero(axis == label)
        margin[:, use] += np.ascontiguousarray(c[:, label]) @ p.beta[use].T
        margin[:, use] -= np.ascontiguousarray(d[:, label]) @ np.abs(p.beta[use]).T
    if len(p.influence):
        v = np.abs(c @ p.influence.T) + d @ np.abs(p.influence).T
        margin -= v.sum(axis=-1)[:, axis]
    result = np.empty((2, len(axis), len(levels)))
    for j, t in enumerate(levels):
        if not np.isfinite(t) or t <= 0.:
            raise ValueError("Positive finite thresholds required")
        logs = log_gaussian_tail(margin-np.log(t), lower, upper)
        result[0, :, j] = logs[:regions.original].max(axis=0)
        result[1, :, j] = logs.max(axis=0)
    return result


def lower_bounds(data, domain, mode, *, cells=CELLS, **settings):
    """Use the full correlated event probability and no sampled observations."""
    t = thresholds(domain)
    continuation = Continuation.from_training(mode, data.xy, domain.axis_scale)
    totals, evidence = [], []
    previous = None
    for g in grouped(data, domain, continuation, **settings):
        if previous != g.design:
            regions = make_sectors(g.design, continuation, domain, cells)
            previous = g.design
        p = posterior_bounds(g)
        conditional = sector_log_tails(regions, p, t)
        totals.append(logsumexp((g.loga+p.lower)[:, None]+conditional, axis=1))
        evidence.append(np.column_stack((g.loga, g.loga+p.lower, g.loga+p.upper)))
    point, lo, hi = logsumexp(np.vstack(evidence), axis=0)
    values = logsumexp(np.stack(totals), axis=0)-hi
    if (not lo <= hi+1.e-9 <= point+2.e-9 or (np.diff(values) > 1.e-9).any()
            or (values[0] > values[1]+1.e-9).any() or (values > 1.e-9).any()):
        raise ArithmeticError("Inconsistent Gaussian sector probabilities")
    details = dict(components=sum(map(len, evidence)), subdivisions=cells, original_sectors=len(PREVIOUS),
                   sectors=len(PREVIOUS)+len(EXTRA), log_event_floor=lo-point, log_event_ceiling=hi-point)
    return details, values


def measure(record, mode, disks, sectors):
    """Fail on population changes or discrepancies with earlier independently summed bounds."""
    slug = record["slug"]
    data, meta = audited_data(record["path"])
    _, domain, _, report, _ = archived(record["folder"])
    digest = meta["input_sha256"]
    if (digest != report["input_sha256"] or meta["vent_lonlat"] != report["vent_lonlat"]
            or data.censored.sum() != data.interval.sum()
            or (mode == CROSSWIND_POLAR and report["fit"]["continuation"] != mode)):
        raise ValueError("Survey edition or conditioning model changed")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    identity = dict(slug=slug, mode=mode, input_sha256=digest)
    t = thresholds(domain)
    start = process_time()
    detail, lower = lower_bounds(data, domain, mode)
    if detail["components"] != 225792 or not np.isfinite(lower).all():
        raise ArithmeticError("Incomplete or invalid sector calculation")
    if slug == "mocho-enco":
        previous = sectors.loc[slug, mode]
        if (previous.input_sha256 != digest or previous.components != detail["components"]
                or previous.cells != CELLS or previous.sectors != detail["original_sectors"]):
            raise ValueError("Incompatible sector control")
        control = np.log([previous.probability_floor_1e4, previous.probability_floor_1e6,
                          previous.probability_floor_planet])
        # V <= I replaces the older row-sum norm allowance. The new lower
        # bound must be at least as high in these rank-deficient examples.
        if (lower[0, 1:] < control-1.e-8).any():
            raise ArithmeticError("The original sector calculation was not reproduced")
        detail["largest_log_control_change"] = np.max(np.abs(lower[0, 1:]-control))
    floors = [dict(**identity, **detail, threshold_km3=x, log_lower_original=lower[0, j],
                   log_lower=lower[1, j], lower_probability=np.exp(lower[1, j]))
              for j, x in enumerate(t)]
    print(slug, mode, "lower", np.exp(lower[1]), "CPU s", process_time()-start, flush=True)
    combined, orders = [], []
    if mode == CROSSWIND_POLAR:
        return floors, combined, orders
    last = None
    for level in (0, 1):
        start = process_time()
        old = disks.loc[slug, mode, level]
        info, raw, clipped, best = upper_bounds(data, domain, mode, level)
        if (old.input_sha256 != digest or old.components != info["components"] or old.cells != info["cells"]):
            raise ValueError("Incompatible complete-disk control")
        for name in ("log_event_floor", "log_event_ceiling"):
            np.testing.assert_allclose([detail[name], info[name]], old[name], atol=1.e-8, rtol=0.)
        np.testing.assert_allclose(raw[0]+np.log(t), np.log(old.upper_km3), atol=1.e-8, rtol=0.)
        current = (raw, clipped, best)
        if not all(np.isfinite(x).all() for x in current):
            raise ArithmeticError("Nonfinite upper bounds")
        if last is not None and any((x > y+1.e-8).any() for x, y in zip(current, last, strict=True)):
            raise ArithmeticError("A moment bound increased on cell refinement")
        last = current
        if (lower[1] > best+1.e-8).any():
            raise ArithmeticError("Incompatible lower and upper results")
        for j, x in enumerate(t):
            row = dict(**identity, **info, level=level, threshold_km3=x)
            for i, order in enumerate(ORDERS):
                orders.append(dict(**row, order=order, log_global_ratio=raw[i, j],
                                   log_component_ratio=clipped[i, j],
                                   global_upper=np.exp(min(0., raw[i, j])),
                                   component_upper=np.exp(min(0., clipped[i, j]))))
            combined.append(dict(**row, lower_probability=np.exp(lower[1, j]),
                                 global_first=np.exp(min(0., raw[0, j])),
                                 component_first=np.exp(min(0., clipped[0, j])),
                                 best_single_order=np.exp(min(0., clipped[:, j].min())),
                                 log_upper=min(0., best[j]), upper_probability=np.exp(min(0., best[j]))))
        print(slug, mode, "upper", level, np.exp(np.minimum(best, 0.)),
              "CPU s", process_time()-start, flush=True)
    return floors, combined, orders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--mode", choices=(CROSSWIND_POLAR, *CANDIDATES), action="append")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    disks = pd.read_csv(EVIDENCE / "enco-envelope/ceilings.csv").set_index(["slug", "mode", "level"])
    sectors = pd.read_csv(EVIDENCE / "continuous-volume/full.csv").set_index(["slug", "mode"])
    records = cases(args.root)
    tables = {name: [] for name in ("lower", "comparison", "orders")}
    for slug in args.case or CASES:
        for mode in args.mode or (CROSSWIND_POLAR, *CANDIDATES):
            result = measure(records[slug], mode, disks, sectors)
            for (name, rows), values in zip(tables.items(), result, strict=True):
                rows.extend(values)
                if rows:
                    pd.DataFrame(rows).to_csv(args.output / (name+".csv"), index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
