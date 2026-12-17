"""Independent conditional check of the 30 April upper limits. Contains data supplied by UKRI."""
from hashlib import sha256
import json
import os

import numpy as np
from scipy.special import log_ndtr, logsumexp, roots_legendre

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular import regional, geometry, report
from . import calbuco_direct as direct
from . import calbuco_withheld as study
from .calbuco_qualifiers import MODE, VENT, evidence_fingerprint, require

SEEDS = list(range(41101, 41109))
PAIR = np.array([1, 2])


def plackett(a, b, rho, order):
    """Log bivariate standard normal CDF by integrating in arcsin(correlation).

    Integrate from -1 correlation for negative rho to avoid subtracting tails.
    The two half angles represent 1 + sin(theta) and 1 - sin(theta).
    """
    a, b, rho = np.broadcast_arrays(a, b, rho)
    require("Invalid correlation", np.all(np.abs(rho) < 1))
    start = np.where(rho < 0, -np.pi / 2, 0.)
    half = (np.arcsin(rho) - start) / 2
    x, w = roots_legendre(order)
    angle = start[..., None] + half[..., None] * (1 + x)
    plus = 2 * np.sin((np.pi / 2 + angle) / 2)**2
    minus = 2 * np.sin((np.pi / 2 - angle) / 2)**2
    exponent = -.25 * ((a + b)[..., None]**2 / plus + (a - b)[..., None]**2 / minus)
    lo = log_ndtr(-np.maximum(a, b))
    hi = log_ndtr(np.minimum(a, b))
    with np.errstate(divide="ignore"):
        increment = logsumexp(exponent + np.log(w), axis=-1) + np.log(half / (2 * np.pi))
        anchor = hi + np.log(-np.expm1(np.minimum(lo - hi, 0)))
    return np.logaddexp(np.where(rho < 0, anchor, log_ndtr(a) + log_ndtr(b)), increment)


def variants(field, blocks):
    """Also match the tiny extra diagonal terms used in the likelihood ratio."""
    for gid, (mt, mh, gain, cov) in blocks.items():
        g = field.groups[gid]
        k = g.gram + np.diag(g.independent**2 + field.data.log_sd**2 + 1e-9)
        f, v = gain[:, PAIR], cov[np.ix_(PAIR, PAIR)]
        h = 1e-11 * field.data.censored
        delta = np.linalg.solve(k + np.diag(h), h[:, None] * f)
        extra = f.T @ (h[:, None] * (f - delta))
        alt = v + .5 * (extra + extra.T) + np.eye(2) * 1.01e-9
        yield gid, (mt, mh[:, PAIR], ((f, v), (f - delta, alt)))


def one(field, target, blocks, power, seed):
    parts, w, receipt = regional.correction(field, power, seed)
    groups = np.array([g for g, _, _ in parts])
    shapes = np.array([j for _, j, _ in parts])
    y = np.stack([v for _, _, v in parts])
    mu = np.empty((2, len(w), 2))
    cov = np.empty((2, len(w), 2, 2))
    for gid in np.unique(groups):
        ix = np.flatnonzero(groups == gid)
        mt, mh, pairs = blocks[gid]
        residual = y[ix] - mt[shapes[ix]]
        for variant, (gain, v) in enumerate(pairs):
            mu[variant, ix] = mh[shapes[ix]] + residual @ gain
            cov[variant, ix] = v
    sd = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    r = cov[:, :, 0, 1] / np.prod(sd, axis=-1)
    a, b = np.moveaxis((target.log_value[PAIR] - mu) / sd, 2, 0)
    estimates = [plackett(a[i], b[i], r[i], n) for i, n in ((0, 64), (0, 32), (1, 64))]
    require("Pair exceeds marginal", np.all(estimates[0] <= np.minimum(log_ndtr(a[0]), log_ndtr(b[0])) + 1e-10))
    return receipt, logsumexp(np.log(w) + estimates, axis=1)


def run():
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        require(key + " must be 1", os.environ.get(key) == "1")
    data, keep, take = study.split()
    target = data.subset(take)
    np.testing.assert_array_equal(direct.SIGN, np.where(target.lower_censored, 1, -1))
    np.testing.assert_array_equal(target.row_ids[PAIR], [18, 19])
    np.testing.assert_allclose(target.log_value[PAIR], np.log(.01), rtol=0., atol=1e-14)
    axis = EarthDomain.wgs84(VENT[1]).axis_scale
    prior = geometry.Continuation.from_training(MODE, data.xy, axis)
    field = regional.SourceField(data.subset(keep), VENT[1], "wrapped", prior)
    blocks = dict(variants(field, direct.condition(field, target, prior)))
    ids = np.array([(g, j) for g, j, _ in field.parts], dtype="<i8")
    result = dict(seeds=SEEDS, training_sha256=evidence_fingerprint(field.data),
                  components_sha256=sha256(ids.tobytes()).hexdigest())
    for level, power in (("coarse", 12), ("fine", 14)):
        rows = [one(field, target, blocks, power, s) for s in SEEDS]
        receipts = [r for r, _ in rows]
        checks = report.numerical_checks(dict(**field.detail, corrections=receipts))
        den = np.array([r["log_evidence_correction"] for r in receipts])
        logs = np.stack([x for _, x in rows]).T
        base, low, alt = logsumexp(logs + den, axis=1) - logsumexp(den)
        result[level] = dict(power=power, checks=checks, log_probability=base,
                             log_by_seed=logs[0].tolist(), log_range=np.ptp(logs[0]),
                             log_change_32=low - base, log_change_diagonal=alt - base)
    return result


if __name__ == "__main__":
    with using_numerics("accelerated"):
        print(json.dumps(run(), indent=2, allow_nan=False))
