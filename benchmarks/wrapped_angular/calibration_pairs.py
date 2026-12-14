"""Use discordance in the saved equal-probability draw pairs to assess Monte Carlo precision."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import rel_entr, xlogy

from .calibration_design import MODES
from .calibration_precision import ALPHA, PLAN, penalty
from .calibration_receipts import check_draws, replay, require
from .calibration_replay import inputs
from .calibration_runs import STUDY, digest
from .enco_draws import QUANTILES, RELEASE_BUDGETS, chernoff_interval

DESIGN = PLAN.with_name("PAIRED.md")
DESIGN_SHA256 = "021d580f02f0afe37944c41a634a8a97fe6c5cbb6dbe42284d6d6848c93d607c"
ARCHIVE_TARGETS = 87
TRUTH_TARGETS = 42
METHODS = ("paired", "bennett", "combined")


def cuts(draws):
    """Count split pairs at every attainable rank. Tied values cross the threshold together."""
    require(draws.ndim == 2 and draws.shape[0] == 2 and draws.size and np.isfinite(draws).all(),
            "Expected two equally sized populations of finite volumes")
    m = draws.shape[1]
    limits = np.sort(draws, axis=0).ravel()
    order = np.argsort(limits, kind="stable")
    values = limits[order]
    # The earlier member of a pair opens a discordance and the later closes it.
    split = np.r_[0, np.cumsum(np.where(order < m, 1, -1))]
    ranks = np.flatnonzero(np.r_[True, values[:-1] < values[1:], True])
    return values, ranks, split[ranks]


def paired_radius(n, q, d, limit):
    """Count error bound at a tilt fixed by the target and budget, independent of d."""
    proxy = n*q*(1.-q)
    t = brentq(lambda x: x/(1-x) + np.log1p(-x) - limit/proxy, 0., 1.-1e-14)
    return (limit + (-t - np.log1p(-t))*d) / t


@lru_cache(maxsize=None)
def variance_limits(n, targets):
    """Outward upper bounds on average within-bin variance for all discordance counts."""
    m = n//2
    require(m > 0 and n == 2*m and targets > 0, "Expected complete draw pairs and a fixed error budget")
    limit = np.log(3 * len(RELEASE_BUDGETS) * targets / ALPHA)
    obs = np.arange(m+1) / m
    lo, hi = obs.copy(), np.ones_like(obs)
    for _ in range(55):
        mid = (lo + hi)/2.
        kl = rel_entr(obs, mid) + rel_entr(1.-obs, 1.-mid)
        outside = m*kl > limit
        hi = np.where(outside, mid, hi)
        lo = np.where(outside, lo, mid)
    return np.minimum(.25, hi*.5), limit


def bennett(n, deviation, variance):
    """The variance allowance is strictly positive at every finite budget in this experiment."""
    return n*((deviation+variance)*np.log1p(deviation/variance) - deviation)


def acceptance(n, q, k, d):
    """Test each possible rank of one fixed unknown quantile, retaining nonmonotone sets."""
    base = penalty(ARCHIVE_TARGETS)
    split = base + np.log(2.)
    distance = abs(k-n*q)
    variance, bound = variance_limits(n, ARCHIVE_TARGETS)
    v = np.minimum(variance[d], q*(1.-q))
    kl = xlogy(k, k/(n*q)) + xlogy(n-k, (n-k)/(n*(1.-q)))
    return dict(
        paired=distance <= paired_radius(n, q, d, base),
        bennett=bennett(n, distance/n, v) <= bound,
        combined=(kl <= split) & (distance <= paired_radius(n, q, d, split)),
    )


def envelope(values, k, accepted, baseline_width):
    """Endpoints of the entire confidence set, including disconnected parts."""
    parts = int(np.sum(accepted & ~np.r_[False, accepted[:-1]]))
    if not parts:
        return dict(parts=0, lower_rank=None, upper_rank=None, lower_km3=None, upper_km3=None,
                    log_width=None, width_ratio=None)
    kept = k[accepted]
    i, j = int(kept[0]), int(kept[-1]+1)
    lo = float(values[i-1]) if i else 0.
    hi = float(values[j-1]) if j <= len(values) else np.inf
    width = np.log(hi/lo) if lo else np.inf
    return dict(parts=parts, lower_rank=i, upper_rank=j, lower_km3=lo, upper_km3=hi,
                log_width=width, width_ratio=width/baseline_width)


def archive_rows(root, original):
    require(len(original) == ARCHIVE_TARGETS and original.survey.nunique() == 29, "Missing archive quantiles")
    for slug, rows in original.groupby("survey"):
        path = root / "eruptions" / slug / "results/wrapped-angular-covariance/earth-integrals.json"
        require(set(rows.earth_integrals_sha256) == {digest(path)}, "Different volume archive")
        joint = json.loads(path.read_text())["joint_volume"]
        draws = np.asarray(joint["final_draws_km3"])
        check_draws(joint, draws)
        values, k, d = cuts(draws)
        require(sorted(rows.probability) == list(QUANTILES), "Different fixed quantile probabilities")
        for row in rows.itertuples():
            width = np.log(row.simultaneous_upper_km3 / row.simultaneous_lower_km3)
            for method, test in acceptance(len(values), row.probability, k, d).items():
                yield dict(survey=slug, endpoint=row.endpoint, probability=row.probability, method=method,
                           draws=len(values), original_log_width=width, **envelope(values, k, test, width))


def historical_limits(n, k, d):
    """Simultaneous fixed-threshold bounds on the CDF at each historical truth."""
    base = penalty(TRUTH_TARGETS)
    split = base + np.log(2.)
    variance, bound = variance_limits(n, TRUTH_TARGETS)
    radius = brentq(lambda x: bennett(n, x, variance[d])-bound, 0., 1., xtol=1e-15) + 1e-14
    lo, hi = chernoff_interval(k, n, split)
    small = paired_radius(n, .025, d, base)/n
    large = paired_radius(n, .025, d, split)/n
    return dict(
        paired=(max(0., k/n-small), min(1., k/n+small)),
        bennett=(max(0., k/n-radius), min(1., k/n+radius)),
        combined=(max(lo, k/n-large), min(hi, k/n+large)),
    )


def truth_rows(release, original):
    require(len(original) == TRUTH_TARGETS, "Missing historical targets")
    for mode in MODES:
        for name, report, arrays in replay(release / f"{mode}.zip", inputs(), 0., mode):
            draws = arrays["draws"]
            targets = original[(original["mode"] == mode) & (original.survey == name)]
            require(set(targets.draw_archive_sha256) == {report["archive_sha256"]}, "Different paired draws")
            for row in targets.itertuples():
                events = draws <= row.truth_km3
                n, k, d = draws.size, np.count_nonzero(events), np.count_nonzero(events[0] != events[1])
                require(k == row.at_or_below and n == row.draws, "Historical count mismatch")
                for method, (lo, hi) in historical_limits(n, k, d).items():
                    if lo > hi:
                        status = "conflict"
                    elif lo >= .025 and hi <= .975:
                        status = "inside"
                    elif hi < .025:
                        status = "below"
                    elif lo > .975:
                        status = "above"
                    else:
                        status = "unresolved"
                    yield dict(survey=name, truth=row.truth, mode=mode, method=method, draws=n, at_or_below=k,
                               discordant=d, cdf_lower=lo, cdf_upper=hi, status=status,
                               original_status=row.simultaneous_status)


def run(root, release, baseline, output, verify):
    require(digest(DESIGN) == DESIGN_SHA256, "Paired precision protocol changed")
    for name, source, func in (("quantiles", root, archive_rows), ("truth", release, truth_rows)):
        original = pd.read_csv(baseline / f"{name}.csv")
        frame = pd.DataFrame(func(source, original))
        require(len(frame) == len(original)*len(METHODS), "Missing comparison rows")
        path = output / f"paired-{name}.csv"
        if verify:
            pd.testing.assert_frame_equal(frame, pd.read_csv(path), rtol=1e-11, atol=1e-13, check_dtype=False)
        else:
            output.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False, float_format="%.15g", lineterminator="\n")
        print(f"{name} {len(frame)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--historical", type=Path, default=STUDY / "historical")
    parser.add_argument("--baseline", type=Path, default=PLAN.parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.root, args.historical, args.baseline, args.output, args.verify)
