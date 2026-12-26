"""Factor the influence of six USGS profiles under the full Mount St. Helens mixture.

Compute deterministic joint-event enclosures before either component screen.
Keep the established rule that fits a partial bed at its documented minimum.
"""
import argparse
from dataclasses import dataclass
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import expit, logsumexp

from .gaussian_box import box_bounds

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, DEFAULT_CONTINUATION, NOISES, SCALES,
    Continuation, basis, local_kernel, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES

HELENS = "abb47e6ee40811288e1a4537c7fdde727841125d92344cb4aac39d83bc4e28ca"
LABELS = ("A1", "A3", "B5", "C1", "C2", "C7")
ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/replay/mount-st-helens-1980-reinspection-fitting.csv"


def read_profile(path):
    data, meta = read_observations(path)
    if (meta["input_sha256"] != HELENS or data.reported_minimum.sum() != 20
            or not np.array_equal(data.interval, data.censored)):
        raise ValueError("Expected the fixed 206-site edition of Mount St. Helens")
    keys = pd.read_csv(path)["EvidenceID"].to_numpy()[data.row_ids-2]
    profiles = np.char.rpartition(keys[data.interval].astype(str), "-")[:, -1]
    order = np.argsort(profiles)
    if tuple(profiles[order]) != LABELS:
        raise ValueError("Unexpected profile names")
    return data, keys, np.flatnonzero(data.interval)[order], meta["vent_lonlat"][1]


def conditional_law(y, mean, gram):
    """Log likelihood at points and joint Gaussian for the remaining rows."""
    n = len(y)
    factor = np.linalg.cholesky(gram)
    white = solve_triangular(factor[:n, :n], (y-mean[:, :n]).T, lower=True)
    logp = (-.5*np.sum(white**2, axis=0) - np.log(factor.diagonal()[:n]).sum()
            - .5*n*np.log(2*np.pi))
    mu = mean[:, n:] + (factor[n:, :n] @ white).T
    return logp, mu, factor[n:, n:] @ factor[n:, n:].T


@dataclass
class Conditional:
    group_logwe: np.ndarray
    means: np.ndarray
    covariance: np.ndarray
    scales: np.ndarray
    lengths: np.ndarray


def condition(points, events, axis, geometry):
    """Evaluate all 256 covariance groups × 882 shape labels before screening."""
    xy = np.vstack((points.xy, events.xy))
    sigma = np.r_[points.log_sd, events.log_sd]
    physical = xy * [1./axis, axis]
    local = {l: local_kernel(physical, physical, l) for f, l, _ in ARCHIVES if f}
    scores, mus, covs, scales, lengths = [], [], [], [], []
    for scale in SCALES:
        mean = transported_mean(xy, axis, scale, geometry)
        for amp, power in GEOMETRIES:
            b = basis(xy, axis, scale, amp, power, "wrapped", geometry)
            signal = b @ b.T
            for noise, (fraction, length, prior) in product(NOISES, ARCHIVES):
                gram = signal + np.diag(sigma**2 + noise**2*(1.-fraction) + 1.e-9)
                if fraction:
                    gram += fraction * noise**2 * local[length]
                logp, mu, cov = conditional_law(points.log_value, mean, gram)
                scores.append(logp + np.log(prior))
                mus.append(mu)
                covs.append(cov)
                scales.append(scale)
                lengths.append(length if fraction else 0.)
    return Conditional(*map(np.asarray, (scores, mus, covs, scales, lengths)))


def odds_summary(conditional, log_prior, lo, hi):
    """Set probability bounds from separate bounds on the subset and complement."""
    base = conditional.group_logwe + log_prior
    lower = logsumexp(base + lo, axis=1)
    upper = logsumexp(base + hi, axis=1)
    result, odds = {}, {}
    for label, classes in (("scale", conditional.scales), ("local", conditional.lengths)):
        for value in np.unique(classes):
            key = f"{label}_{int(value)}km"
            which = classes == value
            a, b = logsumexp(lower[which]), logsumexp(upper[which])
            result[key + "_lo"] = expit(a - logsumexp(upper[~which]))
            result[key + "_hi"] = expit(b - logsumexp(lower[~which]))
            odds[key] = (a, b)
    result["log_odds_48_12_lo"] = odds["scale_48km"][0] - odds["scale_12km"][1]
    result["log_odds_48_12_hi"] = odds["scale_48km"][1] - odds["scale_12km"][0]
    return result


def shapley_bounds(values, n):
    """Average over all insertion orders with interval-valued log odds."""
    if set(values) != set(range(2**n)):
        raise ValueError("Expected every profile subset")
    result = np.zeros((n, 2))
    for i in range(n):
        for subset in values:
            if (1 << i) & subset:
                continue
            weight = 1./(n*comb(n-1, subset.bit_count()))
            a, b = values[subset]
            u, v = values[subset | (1 << i)]
            result[i] += weight*np.array([u-b, v-a])
    return result


def calculate(path, output):
    d, _, ids, lat = read_profile(path)
    axis = EarthDomain.wgs84(lat).axis_scale
    events = d.subset(ids)
    full = Continuation.from_training(DEFAULT_CONTINUATION, d.xy, axis)
    records, summary = [], []
    for minima in (False, True):
        points = d.subset(~d.interval & (minima | ~d.reported_minimum))
        # The polar attenuation and the label prior BOTH depend on survey
        # bearings. Freezing both separates the reading from these two effects.
        reference = condition(points, events, axis, full)
        if reference.group_logwe.size != 225792:
            raise ValueError("Expected all archived component hypotheses")
        values = {"subset": {}, "fixed-prior": {}, "fixed-both": {}}
        for mask in range(1 << len(ids)):
            ix = np.flatnonzero(mask & (1 << np.arange(len(ids))))
            survey = np.vstack((points.xy, events.xy[ix]))
            trained = Continuation.from_training(DEFAULT_CONTINUATION, survey, axis)
            if trained.mode != CROSSWIND_POLAR or trained.support:
                raise ValueError("The likelihood must have the same basis in each subset")
            active = condition(points, events, axis, trained)
            def bounds(cond):
                if not len(ix):
                    return 0., 0.
                return box_bounds(events.log_value[ix], events.interval_log_upper[ix],
                                  cond.means[:, :, ix], cond.covariance[:, ix][:, :, ix])
            margin = bounds(active)
            for scheme, cond, prior, limits in (
                ("subset", active, trained.log_shape_prior, margin),
                ("fixed-prior", active, full.log_shape_prior, margin),
                ("fixed-both", reference, full.log_shape_prior, bounds(reference)),
            ):
                result = odds_summary(cond, prior, *limits)
                row = dict(include_minima=minima, bearing_prior=scheme, subset=mask,
                           profiles=" ".join(LABELS[i] for i in ix), sites=len(survey), **result)
                values[scheme][mask] = result["log_odds_48_12_lo"], result["log_odds_48_12_hi"]
                records.append(row)
            if mask % 8 == 0:
                print("include minima", minima, "mask", mask, flush=True)
        for scheme, results in values.items():
            effects = shapley_bounds(results, len(LABELS))
            for label, (lo, hi) in zip(LABELS, effects, strict=True):
                summary.append(dict(include_minima=minima, bearing_prior=scheme, profile=label,
                                    log_odds_change_lo=lo, log_odds_change_hi=hi))
            print(minima, scheme, "48 versus 12 km", results[0], results[63], flush=True)
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("subsets", records), ("influence", summary)):
        pd.DataFrame(rows).to_csv(output / f"{filename}.csv", index=False,
                                   float_format="%.12g", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calculate(args.input, args.output)
