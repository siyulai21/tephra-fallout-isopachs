"""Time marginal quartiles in 96-location blocks from the frozen 29-case archive."""

import argparse
from math import fsum
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from src.empirical_isopach.core.earth import earth_cells
from src.empirical_isopach.models.wrapped_angular.integrate import PROBABILITIES, RULES
from .enco_quantile import LOG_ATOL, quantiles
from .enco_tail import archived, cases

CASES = ("mocho-enco", "hudson-1991", "el-chichon-1982", "mount-st-helens-1980", "vesuvius-pollena-472")
REGIONS = ("vent", "survey", "outer", "antipodal", "mixed")


def baseline(law, probability):
    """Marginals.quantile at archive 61df518f, retained for matched timing."""
    sd = np.sqrt(np.maximum(law.variances, 1.e-16))
    single = law.means + ndtri(probability)*sd
    if len(single) == 1:
        return single[0]
    lo, hi = single.min(axis=0), single.max(axis=0)
    x = np.clip(law.weights @ single, lo, hi)
    for _ in range(48):
        u = (x - law.means) / sd
        residual = law.weights @ ndtr(u) - probability
        if np.max(np.abs(residual)) < 2.e-12:
            break
        lo = np.where(residual < 0, x, lo)
        hi = np.where(residual > 0, x, hi)
        pdf = law.weights @ (np.exp(-.5*u*u)/sd) / np.sqrt(2*np.pi)
        proposal = x - residual/np.maximum(pdf, 1.e-14)
        x = np.where((proposal >= lo) & (proposal <= hi), proposal, (lo+hi)/2)
    else:
        pending = np.abs(law.cdf(x) - probability) >= 2.e-12
        if pending.any():
            left, right = lo[pending], hi[pending]
            mu, sigma = law.means[:, pending], sd[:, pending]
            for _ in range(60):
                mid = (left+right)/2
                below = law.weights @ ndtr((mid-mu)/sigma) < probability
                left = np.where(below, mid, left)
                right = np.where(below, right, mid)
            x[pending] = (left+right)/2
    return x


def blocks(domain, edges, n=96):
    order, bearings, phase = RULES[-1]
    annuli = [xy for xy, _ in earth_cells(domain, edges, order, bearings, 8., phase)]
    all_xy = np.vstack(annuli)
    # Choose the rim of the annulus closest to the survey radius between
    # the standard radial subdivisions, or a 30 km proxy for coincident radii.
    station = [j for j, end in enumerate(edges[1:]) if end not in (3., 30., 300., domain.rho_max)]
    return dict(
        vent=all_xy[:n],
        survey=annuli[station[0] if station else 1][-n:],
        outer=annuli[-1][len(annuli[-1])//2:len(annuli[-1])//2+n],
        antipodal=all_xy[-n:],
        mixed=all_xy[np.linspace(0, len(all_xy)-1, n).astype(int)],
    )


def matched(law, repeats):
    """Compare only the solve on the same precomputed mixture, alternating order."""
    solvers = (lambda: np.asarray([baseline(law, p) for p in PROBABILITIES]),
               lambda: quantiles(law, PROBABILITIES))
    values = [None, None]
    elapsed = np.zeros((2, repeats))
    for j in range(repeats):
        for k in ((0, 1) if j % 2 == 0 else (1, 0)):
            start = process_time()
            answer = solvers[k]()
            elapsed[k, j] = process_time()-start
            if values[k] is not None:
                np.testing.assert_array_equal(values[k], answer)
            values[k] = answer
    timings = np.median(elapsed, axis=1)
    mass = fsum(law.weights)
    residual = [max(np.max(np.abs(law.cdf(x)/mass-p)) for p, x in zip(PROBABILITIES, estimate, strict=True))
                for estimate in values]
    if not np.isfinite(values).all() or residual[1] >= 2.e-12:
        raise ArithmeticError("Failed complete-mixture CDF check")
    baseline_q, candidate_q = values
    if not np.all(np.diff(candidate_q, axis=0) > 0.):
        raise ArithmeticError("Nonmonotone quantiles")
    change = np.abs(candidate_q - baseline_q)
    # Evaluate through the public CDF independently of the iteration's slope
    # estimates. Both endpoints must straddle the target to resolve location.
    margins = np.array([np.minimum(p - law.cdf(x-LOG_ATOL)/mass, law.cdf(x+LOG_ATOL)/mass - p)
                        for p, x in zip(PROBABILITIES, candidate_q, strict=True)])
    return dict(components=len(law.weights), locations=law.means.shape[1], repeats=repeats,
                baseline_cpu_s=timings[0], candidate_cpu_s=timings[1], speedup=timings[0]/timings[1],
                baseline_cdf_residual=residual[0], candidate_cdf_residual=residual[1],
                log_tolerance=LOG_ATOL, min_bracket_margin=margins.min(),
                unresolved_brackets=(margins <= 0.).sum(),
                max_abs_log_cm_difference=change.max(), differences_gt_1e_7=(change > 1.e-7).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--region", choices=REGIONS, action="append")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected a positive repeat count")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    records = cases(args.root)
    for slug in args.case or CASES:
        reg, domain, edges, report, _ = archived(records[slug]["folder"])
        coords = blocks(domain, edges)
        for region in args.region or REGIONS:
            xy = coords[region]
            radius = domain.rho(xy)
            result = matched(reg.distribution(xy), args.repeats)
            rows.append(dict(slug=slug, posterior_sha256=report["artifacts_sha256"]["posterior.npz"],
                             region=region, min_radius_km=radius.min(), max_radius_km=radius.max(), **result))
            print(slug, region, result, flush=True)
            pd.DataFrame(rows).to_csv(args.output / "timings.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
