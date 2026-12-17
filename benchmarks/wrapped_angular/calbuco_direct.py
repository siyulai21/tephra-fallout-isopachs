"""Direct Calbuco posterior integration at 0934005b1681e0d4585637b902bf7207e021a833.
Contains data supplied by UKRI. See the withheld study for scope and replay.
"""
import json
from hashlib import sha256

import numpy as np
from scipy.special import log_ndtr, ndtri_exp, logsumexp

from benchmarks.wrapped_angular import calbuco_qualifier_fits as fits
from benchmarks.wrapped_angular import calbuco_qualifiers as design
from benchmarks.wrapped_angular.calbuco_qualifiers import require
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular import geometry, regional, report

IDS = "V-Cz.9 V-Cz.19 V-Cz.n.a.1 V-Cz.n.a.2 V-CAL022 V-CAL039 V-CAL044".split()
SIGN = np.array([1, -1, -1, 1, -1, 1, 1])
PATHS = 16
# Exploratory subsets in S3 order. Training is identical for every row.
SUBSETS = {"april": [0, 1, 2, 3], "april30": [1, 2, 3], "july": [4, 5, 6], "nearest": [3, 4]}


def orthant(mu, cov, rng, paths):
    """Log P(mu+Lz>0) per row via sequential truncated normal simulation."""
    n, d = mu.shape
    chol = np.linalg.cholesky(cov)
    z = np.zeros((d, n, paths))
    weight = np.zeros((n, paths))
    for i in range(d):
        shift = mu[:, i, None] + np.einsum("j,jnp->np", chol[i, :i], z[:i])
        log_survival = log_ndtr(shift / chol[i, i])
        weight += log_survival
        if i + 1 < d:
            z[i] = -ndtri_exp(np.log1p(-rng.random((n, paths))) + log_survival)
    return logsumexp(weight, axis=1) - np.log(paths)


def controls():
    rng = np.random.default_rng(29000)
    mu = np.arange(-5., 2.)[None, :]
    x = orthant(mu, np.eye(7), rng, PATHS).item()
    require("Independent orthant check", abs(x - log_ndtr(mu).sum()) < 1e-12)
    errors = {}
    for r in [-0.75, 0.75]:
        p = np.exp(orthant(np.zeros((1, 2)), [[1, r], [r, 1]], rng, 2**19)).item()
        errors[r] = p - (0.25 + np.arcsin(r) / (2 * np.pi))
        require("Correlated orthant check", abs(errors[r]) < 0.001)
    return errors


def condition(source, target, geo):
    """Each cached block returns the observation means, regression and signed residual covariance."""
    d, a = source.data, source.axis
    xy = np.vstack([d.xy, target.xy])
    n = len(d.xy)
    metric = xy * [1 / a, a]
    blocks = {}
    for gid, g in source.groups.items():
        B = geometry.basis(xy, a, g.scale, g.amplitude, g.power, "wrapped", geo)
        K = B @ B.T + g.noise**2 * g.fraction * geometry.local_kernel(metric, metric, g.length)
        K += np.diag(g.independent**2 + np.r_[d.log_sd**2 + 1e-9, target.log_sd**2])
        cross = np.linalg.solve(K[:n, :n], K[:n, n:])
        V = K[n:, n:] - K[n:, :n] @ cross
        mean = geometry.transported_mean(xy, a, g.scale, geo)
        blocks[gid] = mean[:, :n], mean[:, n:], cross, (V + V.T) * 0.5 * np.outer(SIGN, SIGN)
    return blocks


def one(source, target, geo, blocks, power, seed):
    parts, w, receipt = regional.correction(source, power, seed)
    post = regional.Posterior(source.axis, source.data, source.groups, parts, w, {}, "wrapped", geo)
    post._prepare()
    reference = post.distribution(target.xy, True, target.log_sd)
    rng = np.random.default_rng([seed, power, 29009])
    groups = np.array([g for g, j, y in parts])
    single = np.empty((len(w), 7))
    joint = np.empty((len(w), 2))
    extra = {k: np.empty_like(joint) for k in SUBSETS}
    extra_rng = np.random.default_rng([seed, power, 29010])
    for gid in np.unique(groups):
        ix = np.where(groups == gid)[0]
        shapes = [parts[k][1] for k in ix]
        y = np.stack([parts[k][2] for k in ix])
        mt, mh, A, V = blocks[gid]
        m = mh[shapes] + (y - mt[shapes]) @ A
        np.testing.assert_allclose(m, reference.means[ix], atol=1e-9, rtol=0)
        np.testing.assert_allclose(np.diag(V)[None, :] - reference.variances[ix], 0, atol=1e-9)
        mu = (m - target.log_value) * SIGN
        single[ix] = log_ndtr(mu / np.sqrt(np.diag(V)))
        for col, step in enumerate([1, -1]):
            joint[ix, col] = orthant(mu[:, ::step], V[::step, ::step], rng, PATHS)
            for name, subset in SUBSETS.items():
                ids = subset[::step]
                extra[name][ix, col] = orthant(mu[:, ids], V[np.ix_(ids, ids)], extra_rng, PATHS)
    lp = np.log(w)
    marginal = logsumexp(single + lp[:, None], axis=0)
    error = float(np.max(np.abs(marginal - reference.score(target))))
    require("Marginals vs regional posterior", error < 1e-9)
    terms = joint + lp[:, None]
    est = logsumexp(terms, axis=0)
    shares = np.exp(terms - est)
    subsets = {k: logsumexp(value + lp[:, None], axis=0).tolist() for k, value in extra.items()}
    return dict(training=receipt, marginal=marginal.tolist(), reference_max_abs_log=error, subsets=subsets,
                diagonal=float(logsumexp(lp + single.sum(axis=1))), joint=est.tolist(),
                contributor_ess=(1 / (shares**2).sum(axis=0)).tolist(), max_share=shares.max(axis=0).tolist())


def main():
    errors = controls()
    cases, _ = design.scenarios()
    blob, data = cases["signed"]
    fits.identity("signed", 12, blob, data)  # Check engine, backend and arithmetic threads.
    labels = [r["EvidenceID"] for r in design.tab(design.ROOT / design.archive.ACCEPTED)]
    np.testing.assert_array_equal(np.sort(data.row_ids), np.arange(2, 207))
    ix = [np.flatnonzero(data.row_ids == labels.index(k) + 2).item() for k in IDS]
    test = data.subset(ix)
    train = data.subset(~np.isin(np.arange(205), ix))
    require("Split", design.counts(train) == (137, 1, 0, 60) and design.counts(test) == (0, 3, 4, 0))
    np.testing.assert_array_equal(test.lower_censored, SIGN > 0)
    np.testing.assert_allclose(test.log_value, np.log([3, .01, .01, 1, .05, 1.5, 1]), rtol=0, atol=1e-14)
    lat = design.VENT[1]
    geo = geometry.Continuation.from_training(design.MODE, data.xy, EarthDomain.wgs84(lat).axis_scale)
    field = regional.SourceField(train, lat, "wrapped", geo)
    blocks = condition(field, test, geo)
    result = dict(
        training_sha256=design.evidence_fingerprint(train), held_sha256=design.evidence_fingerprint(test),
        shape_sha256=sha256(geo.log_shape_prior.astype("<f8").tobytes()).hexdigest(),
        seeds=list(range(29001, 29009)), paths=PATHS, sites=IDS,
        bivariate_control_errors=errors, details=field.detail,
    )
    for power in [12, 14]:
        rows = []
        for seed in range(29001, 29009):
            row = one(field, test, geo, blocks, power, seed)
            rows.append(row)
        checks = report.numerical_checks(dict(**field.detail, corrections=[r["training"] for r in rows]))
        m, j, d = (np.array([r[key] for r in rows]) for key in ["marginal", "joint", "diagonal"])
        lm = logsumexp(m, axis=0) - np.log(len(rows))
        summary = dict(power=power, checks=checks, log_marginal=lm.tolist(), log_product=lm.sum(),
                       log_joint=(logsumexp(j, axis=0) - np.log(len(rows))).tolist(),
                       log_diagonal=logsumexp(d) - np.log(len(rows)), joint_range=np.ptp(j, axis=0).tolist(),
                       joint_log_se=(np.std(j, ddof=1, axis=0) / np.sqrt(len(rows))).tolist(),
                       marginal_range=np.ptp(m, axis=0).tolist())
        summary.update(
            log_joint_by_seed=j.tolist(),
            max_reference_error=max(r["reference_max_abs_log"] for r in rows),
            min_contributor_ess=min(min(r["contributor_ess"]) for r in rows),
            max_contribution=max(max(r["max_share"]) for r in rows),
            subsets={},
        )
        for name, subset in SUBSETS.items():
            logs = np.array([r["subsets"][name] for r in rows])
            summary["subsets"][name] = dict(
                ids=[IDS[i] for i in subset],
                log_joint=(logsumexp(logs, axis=0) - np.log(len(rows))).tolist(),
                log_range=np.ptp(logs, axis=0).tolist(),
            )
        result[str(power)] = summary
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    with using_numerics("accelerated"):
        main()
