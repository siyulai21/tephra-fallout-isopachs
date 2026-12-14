"""Diagnose two binary64 conditional likelihoods at an extreme Hudson event.

Hold every geometry entry and input log at its original binary64 value.
Accumulate the covariance and condition with Decimal arithmetic. In the
tail use the alternating integral expansion of the Gaussian Mills ratio.
"""

import argparse
import csv
from decimal import Decimal as Dec, localcontext
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import (
    NOISES, SCALES, SHAPES, TAPERED_ADVECTION, Continuation, basis, local_kernel, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES
from .calibration_events import candidate_groups, conditional, gaussian_block
from .enco_censored import event_box
from .enco_tail import archived, cases


SLUG = "hudson-1991"
MODE = TAPERED_ADVECTION
LABEL = 17099
INPUT = "478e9137254c4f1cfa3fbeba92e938db94292bf5d077b9cada0abb3083cc5376"
GROUP, SHAPE = divmod(LABEL, 3*len(SHAPES))
PRECISIONS = (58, 76)
PI = Dec("3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628")


def dec(number):
    """Convert the represented binary value, without a display-precision detour."""
    return Dec.from_float(float(number))


def log_tail(x, order=20):
    """Adjacent partial sums bracket the Mills ratio before rounding."""
    if x < 300:
        raise ValueError("The fixed short expansion requires this extreme tail")
    total = term = 1/x
    for j in range(1, order+1):
        term *= -(2*j-1)/(x*x)
        total += term
    if abs(term)*(2*order+1) > Dec("1e-66")*total*(x*x):
        raise ArithmeticError("The Mills expansion needs additional terms")
    return (-x*x-(2*PI).ln())/2+total.ln()


def log_interval(lo, hi):
    if hi < 0:
        lo, hi = -hi, -lo
    if not lo < hi:
        raise ValueError("Expected an ordered interval")
    near, far = log_tail(lo), log_tail(hi)
    return near+(1-(far-near).exp()).ln()


def dot(a, b):
    return sum((x*y for x, y in zip(a, b, strict=True)), Dec(0))


def covariance(design, distance, noise, fraction, log_sd):
    """Assemble the lower triangle, using high precision for dot products and sums."""
    b = [list(map(dec, row)) for row in design]
    q = dec(noise)**2
    f = dec(fraction)
    result = []
    for i in range(len(b)):
        row = [dot(b[i], b[j])+f*q*dec(distance[i, j]) for j in range(i+1)]
        row[i] += (1-f)*q+dec(log_sd[i])**2+Dec("1e-9")
        result.append(row)
    return result


def decimal_condition(k, y, mean):
    """A separately implemented lower Cholesky factor and forward substitution."""
    chol, z = [], []
    for i, row in enumerate(k):
        a = []
        for j in range(i):
            a.append((row[j]-dot(a, chol[j][:j]))/chol[j][j])
        sd = (row[i]-dot(a, a)).sqrt()
        mu = dec(mean[i])+dot(a, z)
        if i == len(k)-1:
            return mu, sd
        z.append((dec(y[i])-mu)/sd)
        chol.append(a+[sd])
    raise ValueError("No event observation")


def input_blocks(root):
    record = cases(root)[SLUG]
    raw, meta = audited_data(record["path"])
    _, _, _, report, _ = archived(record["folder"])
    if (meta["input_sha256"] != INPUT or report["input_sha256"] != INPUT
            or meta["vent_lonlat"] != report["vent_lonlat"]):
        raise ValueError("The Hudson input or vent differs from the historical comparison")
    np.testing.assert_array_equal(raw.row_ids, report["fit"]["training_rows"])
    latitude = meta["vent_lonlat"][1]
    axis = EarthDomain.wgs84(latitude).axis_scale
    d = raw.canonical()
    observed = ~d.censored
    indices = np.r_[np.flatnonzero(observed), np.flatnonzero(~observed)]
    if d.censored.sum() != 1 or d.interval.sum() != 1:
        raise ValueError("Require the original single Hudson interval")
    means, signal, ind, *_ = next(islice(candidate_groups(d, latitude, MODE), GROUP, None))
    _, mu, v, errors = gaussian_block(d, means, signal, ind)
    _, lo, hi, lp, _ = conditional(d, means, signal, ind)
    calibration = ((signal+np.diag(errors))[np.ix_(indices, indices)],
                   mu[SHAPE, 0], np.sqrt(v[0, 0]), lo[SHAPE, 0], hi[SHAPE, 0], lp[SHAPE, 0])

    geom, block = divmod(GROUP, len(ARCHIVES)*len(NOISES))
    scale, pair = divmod(geom, len(GEOMETRIES))
    noise, local = divmod(block, len(ARCHIVES))
    f, length, _ = ARCHIVES[local]
    scale, noise = SCALES[scale], NOISES[noise]
    continuation = Continuation.from_training(MODE, raw.xy, axis)
    d = d.subset(indices)
    m = transported_mean(d.xy, axis, scale, continuation)
    np.testing.assert_array_equal(m, means[:, indices])
    design = basis(d.xy, axis, scale, *GEOMETRIES[pair], "wrapped", continuation)
    xy = d.xy*[1./axis, axis]
    kernel = local_kernel(xy, xy, length)
    k = design @ design.T + np.diag(d.log_sd**2 + (1.-f)*noise**2 + 1.e-9)
    k += f*noise**2*kernel
    chol = np.linalg.cholesky(k)
    z = solve_triangular(chol[:-1, :-1], (d.log_value[:-1]-m[:, :-1]).T, lower=True).T
    predicted = m[:, -1:]+z @ chol[-1:, :-1].T
    factor = chol[-1:, -1:]
    sd = np.linalg.norm(factor, axis=1)
    lower, upper = d.log_value[-1:], d.interval_log_upper[-1:]
    box = event_box(predicted, factor, lower, upper)
    censored = (k, predicted[SHAPE, 0], sd[0], ((lower-predicted[SHAPE])/sd)[0],
                ((upper-predicted[SHAPE])/sd)[0], box.log_ceiling[SHAPE])
    reference = covariance(design, kernel, noise, f, d.log_sd)
    return (meta["input_sha256"], reference, d.log_value, m[SHAPE], dec(lower[0]), dec(upper[0]),
            {"calibration": calibration, "event_box": censored})


def calculate(root, precision=76):
    """Introduce one binary64 stage at a time, keeping later stages in Decimal."""
    with localcontext() as context:
        context.prec = precision
        digest, reference, y, mean, lo, hi, routes = input_blocks(root)
        rows = []

        def append(route, stage, mu, sigma, lower=None, upper=None, logp=None):
            if lower is None:
                lower, upper = (lo-mu)/sigma, (hi-mu)/sigma
            if logp is None:
                logp = log_interval(lower, upper)
            if rows:
                start = (rows[-1]["log_probability"] if rows[-1]["route"] == route
                         else rows[0]["log_probability"])
            else:
                start = logp
            rows.append(dict(slug=SLUG, input_sha256=digest, mode=MODE, component=LABEL, group_id=GROUP,
                             shape_id=SHAPE, digits=precision, route=route, stage=stage,
                             conditional_mean=mu, conditional_sd=sigma, standardized_lower=lower,
                             standardized_upper=upper, log_probability=logp, log_increment=logp-start))

        append("common", "reassembled", *decimal_condition(reference, y, mean))
        for route, (k, mu, sd, low, high, logp) in routes.items():
            np.testing.assert_array_equal(k, k.T)
            rounded = [list(map(dec, row[:i+1])) for i, row in enumerate(k)]
            append(route, "assembled", *decimal_condition(rounded, y, mean))
            append(route, "conditioned", dec(mu), dec(sd))
            append(route, "standardized", dec(mu), dec(sd), dec(low), dec(high))
            append(route, "evaluated", dec(mu), dec(sd), dec(low), dec(high), dec(logp))
        return rows


def compare(root):
    low, high = (calculate(root, precision) for precision in PRECISIONS)
    for a, b in zip(low, high, strict=True):
        if (a["stage"] != b["stage"] or a["route"] != b["route"]
                or abs(a["log_probability"]-b["log_probability"]) > Dec("1e-40")):
            raise ArithmeticError("The Decimal control is not stable at the stated precision")
    return low+high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = compare(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "hudson-roundoff.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["digits"], row["route"], row["stage"],
              f'{row["log_probability"]:.20f}', f'{row["log_increment"]:.6e}')


if __name__ == "__main__":
    main()
