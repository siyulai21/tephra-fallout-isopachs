"""Assess the influence of conditional volume constraints on a 97.5th percentile."""
import argparse
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from . import enco_moment_data as history
from .enco_moment_checks import controls
from .enco_moment_transfer import compare, log_caps, tangency
from .enco_overlap import TOL, LOG_TOL, Weights
from .enco_overlap_data import DISK, SLUG, POINT, LOW64, HIGH64, LOW256, HIGH256, discrepancy
from .enco_overlap_study import fingerprint
from .enco_tail import cases


def cutoff(lower, upper):
    if not 0. <= lower <= upper <= 1.:
        raise ArithmeticError("Incompatible probability limits")
    return "above" if lower > .025 else "at most" if upper < .025 else "unresolved"


def widened(x, amount):
    return min(1., x+amount)


def parameters(logs, top, sigma, shifts, left, right, adverse):
    """Expand absolute log envelopes before constructing normalized masses or conditional caps."""
    uncertainty = LOG_TOL if adverse else 0.
    epsilon = TOL if adverse else 0.
    p, q = [Weights.from_logs(x[:, :, left].ravel()-uncertainty,
                              x[:, :, right].ravel()+uncertainty) for x in logs]
    low = logs[1, :, :, left]-uncertainty
    up = top+uncertainty
    log_mean = logsumexp(up)-q.log_evidence_low
    join = tangency(np.maximum(0., sigma-epsilon))
    arm = shifts.ravel()+epsilon
    if not (np.isfinite(arm).all() and np.isfinite(log_mean)
            and np.isfinite(low).all() and np.isfinite(up).all()
            and all(np.isfinite(w).all() for w in (p.low, p.high, q.low, q.high))):
        raise ArithmeticError("Unresolved mass, displacement or moment")
    return p, q, up-low, join, arm, log_mean


def threshold(old, p, q, log_moment, join, shifts, log_mean, adverse):
    """One physical threshold. Direct conditional limits precede the aggregate constraint."""
    eps = TOL if adverse else 0.
    t = old["threshold_km3"]
    earlier = {k: widened(old[k], eps) for k in ("p_previous", "q_previous")}
    floors = {k: max(0., old[k]-eps) for k in ("p_floor", "q_floor")}
    log_t = np.log(t)
    full = float(np.exp(min(0., log_mean-log_t)))
    markov, gaussian = log_caps(log_moment-log_t, join)
    if np.any(gaussian > markov) or np.any(markov > 0.):
        raise ArithmeticError("Invalid conditional cap ordering")
    rows, prices = [], []
    for method, bound in (("aggregate", np.zeros_like(markov)), ("markov", markov),
                          ("gaussian", gaussian)):
        cap = bound.ravel()
        result, trial = compare(p, q, shifts, cap, earlier["q_previous"], full)
        result.update(p_decision=widened(result["p_upper"], eps),
                      q_decision=widened(result["q_direct"], eps))
        rows.append(dict(method=method, **result))
        prices.extend(dict(method=method, **offer) for offer in trial)
    for a, b in zip(rows, rows[1:]):
        if any(b[k] > a[k]+TOL for k in ("q_direct", "p_direct")):
            raise ArithmeticError("Nested caps enlarged a direct bound")
    p_upper = min(earlier["p_previous"], *(row["p_decision"] for row in rows))
    q_upper = min(earlier["q_previous"], widened(full, eps), *(row["q_decision"] for row in rows))
    # Leave the unrefined first-term cancellation fallback visible at the
    # same registered prices, before the extra analytical check.
    p_check = min(earlier["p_previous"], *(widened(row["p_unrefined"], eps) for row in rows))
    if p_check < p_upper-TOL:
        raise ArithmeticError("Nonmonotone arithmetic verification")
    outcome = dict(**earlier, **floors, global_markov=full,
                   sigma_zero=int((join.sigma == 0.).sum()), cap_equal=int((markov == gaussian).sum()),
                   cap_rounded_unit=int(((gaussian == 0.) & (join.sigma > 0.)).sum()),
                   p_upper=p_upper, q_upper=q_upper, p_unrefined=p_check,
                   p_975=cutoff(floors["p_floor"], p_upper), q_975=cutoff(floors["q_floor"], q_upper),
                   p_975_unrefined=cutoff(floors["p_floor"], p_check),
                   p_gt_q=bool(floors["p_floor"] > q_upper))
    return outcome, rows, prices


def calculate(slug, logs, top, sigmas, shifts, tables):
    rows = dict(means=[], methods=[], decisions=[], prices=[])
    levels = ((0, POINT, POINT),) if slug == SLUG else ((64, LOW64, HIGH64), (256, LOW256, HIGH256))
    for step, left, right in levels:
        older = history.original_levels(slug, step, tables)
        saved = tables["means"].set_index(["slug", "subdivisions"]).loc[(slug, step)]
        for adverse in (False, True):
            key = dict(slug=slug, subdivisions=step, adverse=adverse)
            args = parameters(logs, top, sigmas, shifts, left, right, adverse)
            p, q, log_moment, join, arm, log_mean = args
            uncertainty = LOG_TOL if adverse else 0.
            checks = dict(log_numerator_error=discrepancy(logsumexp(top)+uncertainty,
                                                         saved.q_log_numerator_upper+uncertainty, LOG_TOL),
                          log_denominator_error=discrepancy(q.log_evidence_low,
                                                           saved.q_log_evidence_low-uncertainty, LOG_TOL),
                          log_mean_error=discrepancy(log_mean, np.log(saved.q_upper_km3)+2.*uncertainty,
                                                    LOG_TOL))
            rows["means"].append(dict(**key, **checks, log_numerator=logsumexp(top)+uncertainty,
                                      log_denominator=q.log_evidence_low, upper_km3=np.exp(log_mean),
                                      min_log_moment=log_moment.min(), max_log_moment=log_moment.max(),
                                      min_log_p=p.low.min(), min_log_q=q.low.min(),
                                      min_sigma=join.sigma.min(), max_sigma=join.sigma.max(),
                                      bracket_max_width=(join.right-join.left).max(),
                                      max_shift=arm.max()))
            for earlier in older:
                result, methods, prices = threshold(earlier, *args, adverse)
                stamp = dict(**key, threshold_km3=earlier["threshold_km3"])
                rows["decisions"].append(dict(**stamp, **result))
                rows["methods"].extend(dict(**stamp, **r) for r in methods)
                rows["prices"].extend(dict(**stamp, **r) for r in prices)
    return rows


def run(root, previous):
    sources, version, tables = history.inventory(__file__)
    collection = dict(sources=sources, surveys=[], groups=[], **controls())
    records = cases(root)
    for slug in DISK:
        start = process_time()
        record = records[slug]
        logs, shifts, top, saved, meta = history.load(previous, record, version, tables)
        diagnostics, sigma, check = history.scales(record, logs, shifts, saved, tables)
        collection["surveys"].append(dict(**check, **meta))
        collection["groups"].extend(diagnostics)
        results = calculate(slug, logs, top, sigma, shifts, tables)
        if fingerprint(record, version) != meta["checkpoint"]:
            raise ValueError("Survey changed during evaluation")
        for k, v in results.items():
            collection.setdefault(k, []).extend(v)
        print(slug, "verified CPU s", process_time()-start, flush=True)
    if sources != history.inventory(__file__)[0]:
        raise ValueError("Source changed during calculation")
    return collection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if any(args.output.iterdir()):
        raise ValueError("Use a fresh output folder")
    start = process_time()
    results = run(args.root, args.previous)
    for k, v in results.items():
        pd.DataFrame(v).to_csv(args.output/(k+".csv"), index=False)
    print("CPU s", process_time()-start, flush=True)


if __name__ == "__main__":
    main()
