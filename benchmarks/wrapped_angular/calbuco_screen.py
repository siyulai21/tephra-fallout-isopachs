"""Exploratory check of the omitted mixture for Calbuco observed inequalities.

Contains data supplied by UKRI. See the derivation in qualifiers/withheld/SCREEN.md.
Log likelihoods omit the same constant group prior as calbuco_withheld.evidence.
"""

from hashlib import sha256
from itertools import product
import json
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cho_solve
from scipy.special import logsumexp

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular import geometry, regional
from src.empirical_isopach.models.wrapped_angular.conditioning import BedConditioner
from . import calbuco_withheld as study
from .calbuco_direct import SUBSETS
from .calbuco_qualifiers import MODE, VENT, require


def grid(data, axis, prior):
    """Enumerate the unfiltered regional grid in engine order, one group at a time."""
    xy = data.xy
    metric = xy * [1 / axis, axis]
    local = {l: geometry.local_kernel(metric, metric, l) for f, l, _ in regional.ARCHIVES if f}
    for scale in geometry.SCALES:
        mean = geometry.transported_mean(xy, axis, scale, prior)
        for amplitude, power in regional.GEOMETRIES:
            b = geometry.basis(xy, axis, scale, amplitude, power, "wrapped", prior)
            signal = b @ b.T
            for n, (frac, length, weight) in product(geometry.NOISES, regional.ARCHIVES):
                gram = signal + frac * n**2 * local[length] if frac else signal
                yield regional.Group(scale, amplitude, power, n, frac, length, mean, b, gram,
                                     weight, n * np.sqrt(1 - frac))


def log_box_factor(u):
    """Log sinh(u)/u for u >= 0. Use the upper bound u²/6 near zero."""
    x = np.maximum(1e-4, u)
    return np.where(u < 1e-4, u**2 / 6, x + np.log(-np.expm1(-2 * x) / (2 * x)))


def tilt(mean, cov, signs=None):
    # A nonnegative choice suffices for an upper bound. Optimization only tightens it.
    # For a batch of different sign patterns, keep t in the original coordinates.
    t = np.zeros_like(mean)
    for _ in range(4):
        for i in range(cov.shape[0]):
            sign = 1 if signs is None else signs[:, i]
            step = t[:, i] - (mean[:, i] + t @ cov[i]) / cov[i, i]
            t[:, i] = sign * np.maximum(0, sign * step)
    scale = np.sqrt(2 * np.pi / np.linalg.inv(cov).diagonal())
    cap = -np.log(np.maximum(1, abs(t) * scale)).sum(axis=1)
    return t, (t * (mean + .5 * t @ cov)).sum(axis=1) + cap


def box(data, group, log_prior, x, y):
    """Density tangent over exact and interval rows x, Gaussian prediction at y."""
    variance = group.independent**2 + data.log_sd**2 + 1e-9 + 1e-11 * data.censored
    cov = group.gram + np.diag(variance)
    chol = np.linalg.cholesky(cov[np.ix_(x, x)])
    interval = data.interval[x]
    width = data.interval_log_upper[x][interval] - data.log_value[x][interval]
    dx = data.log_value[x] - group.mean[:, x]
    dx[:, interval] += width / 2
    alpha = cho_solve((chol, True), dx.T).T
    const = (-.5 * len(x) * np.log(2 * np.pi) - np.log(chol.diagonal()).sum()
             - .5 * (alpha * dx).sum(axis=1) + np.log(width).sum() + log_prior + np.log(group.prior))
    cross = cov[np.ix_(y, x)]
    gain = cho_solve((chol, True), cross.T).T
    mean = group.mean[:, y] - data.log_value[y] + dx @ gain.T
    residual = cov[np.ix_(y, y)] - gain @ cross.T
    return const, -alpha[:, interval], width, mean, gain[:, interval], residual


def bounds(data, group, log_prior, selections):
    """Bound all shapes at once. Each selection indexes one-sided rows in data."""
    x = np.flatnonzero(~data.censored | data.interval)
    y = np.flatnonzero(data.censored & ~data.interval)
    const, tangent, width, mean, gain, residual = box(data, group, log_prior, x, y)
    sign = np.where(data.lower_censored[y], 1, -1)
    result = {}
    for key, rows in selections.items():
        ix = np.flatnonzero(np.isin(y, rows))
        require("One-sided rows", len(ix) == len(rows) > 0)
        directions = np.broadcast_to(sign[ix], (len(mean), len(ix)))
        t, log_cap = tilt(mean[:, ix], residual[np.ix_(ix, ix)], directions)
        slope = tangent + t @ gain[ix]
        result[key] = const + log_cap + log_box_factor(abs(slope * width / 2)).sum(axis=1)
    return result


def witness(data, keep, take, group, gid, shape, prior, reference):
    """An excluded component can dominate an extreme smooth marginal."""
    train = data.subset(keep)
    engine = BedConditioner(train)
    state = engine.evaluate(0, group.gram[np.ix_(keep, keep)], group.mean[shape, keep], group.independent)
    model = SimpleNamespace(data=train, parts=[(0, shape, state)], weights=np.ones(1))
    offset = (state["logz"] + np.log(group.prior) + prior.log_shape_prior[shape]
              - reference["models"]["train"]["log_normalizer_before_correction"])
    updates = {0: study.conditional(group, data, keep, take)}
    draws = []
    for seed in (372661, 372662):
        parts, weights, receipt = regional.correction(model, 14, seed)
        log_share = offset + receipt["log_evidence_correction"]
        pred = study.predict({0: group}, updates, keep, take, data.subset(take), parts, weights)
        draws.append(dict(seed=seed, log_train_share=log_share,
                          log_smooth_contribution=(log_share + np.log(pred[0])).tolist(),
                          log_observed_contribution=(log_share + np.log(pred[2])).tolist()))
    return dict(group=gid, shape=shape, max_ep_residual=state["ep_residual"], draws=draws)


def run():
    reference = json.loads((study.FOLDER / "ratio.json").read_text())
    data, keep, take = study.split()
    lat = VENT[1]
    axis = EarthDomain.wgs84(lat).axis_scale
    prior = geometry.Continuation.from_training(MODE, data.xy, axis)
    train = regional.SourceField(data.subset(keep), lat, "wrapped", prior)
    ids = np.array([(gid, shape) for gid, shape, _ in train.parts], dtype="<i8")
    require("Support changed", sha256(ids.tobytes()).hexdigest() ==
            reference["models"]["train"]["ordered_ids_sha256"])
    require("Witness sites", reference["sites"] == [entry[1] for entry in study.TARGETS])
    fixed = keep[data.censored[keep] & ~data.interval[keep]]
    selections = {"train": fixed, "matched": np.r_[fixed, take]}
    for key, positions in SUBSETS.items():
        selections[key] = np.r_[fixed, take[positions]]
    for name, index in zip(reference["sites"], take, strict=True):
        selections[name] = np.r_[fixed, index]
    total = {key: -np.inf for key in selections}
    example = None
    count = 0
    for gid, group in enumerate(grid(data, axis, prior)):
        if gid in train.groups:
            expected = train.groups[gid]
            np.testing.assert_allclose(group.gram[np.ix_(keep, keep)], expected.gram, atol=1e-11)
            np.testing.assert_allclose(group.mean[:, keep], expected.mean, atol=1e-11)
        omit = np.ones(len(prior.log_shape_prior), dtype=bool)
        omit[ids[ids[:, 0] == gid, 1]] = False
        count += int(omit.sum())
        if gid == 63:
            require("Witness on support", omit[803])
            example = witness(data, keep, take, group, gid, 803, prior, reference)
        for key, log_mass in bounds(data, group, prior.log_shape_prior, selections).items():
            require("Nonfinite envelope", np.isfinite(log_mass).all())
            total[key] = np.logaddexp(total[key], logsumexp(log_mass[omit]))
    require("Incomplete grid", count + len(ids) == train.detail["proposed"] and example is not None)
    ref = reference["fine"]["log_average_evidence"]
    change = {k: np.logaddexp(0., total[k] - ref[k]) for k in ("train", "matched")}
    return dict(omitted=count, retained=len(ids), log_upper_mass=total, witness=example,
                screening_log_shift=[-change["train"], change["matched"]])


if __name__ == "__main__":
    with using_numerics("accelerated"):
        print(json.dumps(run(), allow_nan=False, indent=2))
