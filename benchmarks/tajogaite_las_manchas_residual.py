"""Post hoc diagnostic for the unexpectedly small Las Manchas primary-field response.

Run only after verifying the complete four-way registered comparison. Re-fit
two existing designs, with no new model choice, held-out folds or quadrature.
Only the omission is a prediction at a location outside the fitting inputs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer
from scipy.linalg import solve
from scipy.special import log_ndtr, logsumexp

from benchmarks import tajogaite_las_manchas as lm
from benchmarks import tajogaite_las_manchas_fit as comparison
from src.empirical_isopach.core.distributions import Marginals
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.geometry import basis, transported_mean


LOG_T = np.log(float(lm.DEPTH))
EPSILON = 1.e-9


def kernel(xy, query, axis, scale):
    """Matérn-3/2 correlation using independent spherical chord calculations."""
    def lifted(p):
        x, y = np.asarray(p).T
        x, y = x / axis, y * axis
        r = 6371.007180918
        d = (x*x+y*y)/(2.*r)
        factor = np.sqrt(np.maximum(1.-d/(2.*r), 0.))
        return np.column_stack((factor*x, factor*y, -d))

    distance = np.linalg.norm(lifted(xy) - lifted(query), axis=1)
    s = np.sqrt(3.) * distance / scale
    return (1.+s) * np.exp(-s)


def projection(gram, cross, diagonal, nugget):
    """Direct Gaussian conditional weights and variances at the single probe."""
    matrix = gram + np.diag(nugget)
    weights = solve(matrix, cross, assume_a="pos")
    variance = diagonal - np.sum(cross * weights, axis=0)
    if not np.isfinite(weights).all() or np.min(variance) < -1.e-10:
        raise ArithmeticError("Invalid conditional weights or variance")
    return weights, np.maximum(variance, 1.e-12)


def components(posterior, query, index):
    """Factor by covariance class, conditioning directly on the measured logs.

    Use the retained posterior shape rows and component weights. Recalculate
    each point law via K^-1 times the target covariance, independently of the
    stored coefficient means or inverse-residual products.
    """
    d, axis, geometry = posterior.data, posterior.axis, posterior.continuation
    if d.censored.any() or d.log_sd.any():
        raise ValueError("This analytic diagnostic is for these two point-data designs only")
    n = len(posterior.weights)
    mu, var = np.empty((2, n)), np.empty((2, n))
    local, noise = np.empty(n), np.empty(n)
    gains = np.empty((3, n)) if index is not None else None
    mass = {}
    for gid, (ii, j, *_) in posterior.geometry.items():
        g = posterior.groups[gid]
        at = basis(query, axis, g.scale, g.amplitude, g.power, posterior.covariance, geometry)[0]
        diagonal = at @ at
        regional = g.basis @ at
        local_var = g.noise**2 * g.fraction
        total = regional + local_var * kernel(d.xy, query, axis, g.length)
        prior_mean = transported_mean(query, axis, g.scale, geometry)[j, 0]
        cross = np.column_stack((regional, total))
        marginal = np.array([diagonal, diagonal + local_var])
        nugget = np.full(len(d.xy), g.independent**2 + EPSILON)
        w, v = projection(g.gram, cross, marginal, nugget)
        mu[:, ii] = prior_mean[None, :] + ((d.log_value - g.mean[j]) @ w).T
        var[:, ii] = v[:, None]
        local[ii], noise[ii] = local_var, g.independent**2
        if index is not None:
            # At a training site the cross-covariance is the actual column
            # of the latent Gram matrix, even after the input was sorted.
            np.testing.assert_allclose(g.gram[:, index], total, rtol=1.e-10, atol=2.e-11)
            np.testing.assert_allclose(g.mean[j, index], prior_mean, rtol=1.e-11, atol=2.e-11)
            h_primary, h_site = w[index]
            gains[:, ii] = np.array([h_primary, h_site-h_primary, 1.-h_site])[:, None]
            np.testing.assert_allclose(v[1], h_site*nugget[index], rtol=2.e-9, atol=1.e-10)
        label = f"length_{int(g.length)}km" if g.fraction else "independent_only"
        mass[label] = mass.get(label, 0.) + float(posterior.weights[ii].sum())
    weights = posterior.weights
    if not np.isclose(sum(mass.values()), 1., atol=1.e-12, rtol=0.):
        raise ArithmeticError("Group weights do not add to unity")
    result = {
        "primary": Marginals(weights, mu[0, :, None], var[0, :, None]),
        "primary_plus_local": Marginals(weights, mu[1, :, None], var[1, :, None]),
        "repeat_preserved_bed": Marginals(weights, mu[1, :, None], (var[1]+noise)[:, None]),
        "fresh_independent_residual": Marginals(weights, mu[0, :, None], (var[0]+local+noise)[:, None]),
    }
    errors = {}
    for name, noisy in (("primary", False), ("repeat_preserved_bed", True)):
        a, b = result[name], posterior.distribution(query, noise=noisy)
        dm = float(np.max(np.abs(a.means-b.means)))
        dv = float(np.max(np.abs(a.variances-b.variances)))
        if max(dm, dv) > 1.e-8:
            raise ArithmeticError(f"Direct Gaussian replay differs for {name}")
        errors[name] = dict(max_abs_log_mean=dm, max_abs_log_variance=dv)
    # This weighted derivative holds retained components, weights, and the
    # support-dependent continuation fixed. It is not the effect of refitting.
    slope = None
    if gains is not None:
        np.testing.assert_allclose(gains.sum(axis=0), np.ones(n), rtol=0., atol=1.e-12)
        slope = dict(zip(("primary", "local_residual", "independent_plus_jitter"),
                         (gains @ weights).tolist(), strict=True))
    return result, dict(comparison_errors=errors, posterior_mass=dict(sorted(mass.items())),
                        fixed_component_log_response=slope)


def summarize(law):
    weights = np.log(law.weights)
    mu, var = law.means[:, 0], law.variances[:, 0]
    z = (LOG_T-mu)/np.sqrt(var)
    log_survival = float(logsumexp(weights + log_ndtr(-z)))
    log_density = float(logsumexp(weights - .5*(np.log(2.*np.pi*var)+z*z)))
    q = [float(np.exp(law.quantile(p)[0])) for p in (.025, .25, .5, .75, .975)]
    mean = law.weights @ mu
    sd = np.sqrt(law.weights @ (var + (mu-mean)**2))
    return dict(quantiles_cm=q, log_observed_over_median=float(LOG_T - np.log(q[2])),
                mean_log_cm=float(mean), sd_log_cm=float(sd),
                standardized_log_residual=float((LOG_T-mean)/sd), prob_ge_100cm=float(np.exp(log_survival)),
                log_density_per_log_cm=log_density)


def locate(tables):
    omitted, _, _ = lm.load_table(tables["omit"][1])
    added, _, _ = lm.load_table(tables["section"][1])
    rows = lm.read_csv_from_bytes(tables["section"][1])
    if rows[-1] != {**lm.point(), lm.MARKER: ""} or [r["EvidenceID"] for r in rows].count("LM") != 1:
        raise ValueError("Expected exactly one measured LM row")
    match = added.row_ids == 284
    if match.sum() != 1 or not np.isclose(added.log_value[match][0], LOG_T, rtol=0., atol=1.e-12):
        raise ValueError("Canonical row identity differs")
    for field in vars(omitted):
        if not np.array_equal(getattr(added, field)[~match], getattr(omitted, field), equal_nan=True):
            raise ValueError(f"Additional observations changed in {field}")
    xy = added.xy[match]
    inverse = Transformer.from_crs(
        f"+proj=laea +lon_0={lm.VENT[0]} +lat_0={lm.VENT[1]} +datum=WGS84 +units=km +type=crs",
        "EPSG:4326", always_xy=True)
    position = inverse.transform(*xy[0])
    separation = lm.GEOD.inv(*lm.LM, *position)[2]
    if separation > .01:
        raise ValueError("LM does not round-trip through the fitted coordinates")
    return int(np.flatnonzero(match)[0]), added.subset(match), float(separation)


def check_scenario(name, blob, expected, target, index):
    data, meta, geometry = lm.load_table(blob)
    # fit() uses only data for training and the target for scoring. Pass LM
    # through both the ordinary scoring routine and the direct solve.
    post, posterior, scores, detail = fit(data, lm.VENT[1], continuation=geometry.mode, target=target)
    checks = comparison.diagnostics(detail)
    if checks != expected["numerics"] or not checks["passed"] or not np.array_equal(data.row_ids, posterior.data.row_ids):
        raise ValueError("Refit ordered observations or training numerics differ")
    if index is not None and (posterior.data.row_ids[index] != 284 or data.row_ids[index] not in detail["training_rows"]):
        raise ValueError("LM missing from training receipt")
    with TemporaryDirectory() as tmp:
        packet = Path(tmp) / "posterior.npz"
        comparison.packet.write(packet, post, meta)
        comparison.check_digest(packet, expected["posterior_sha256"])
    laws, detail = components(posterior, target.xy, index)
    summaries = {k: summarize(v) for k, v in laws.items()}
    if list(scores["row_id"]) != [284] or list(scores["kind"]) != ["point"]:
        raise ValueError(f"Unexpected scoring target for {name}")
    primary, repeat = summaries["primary"], summaries["repeat_preserved_bed"]
    fields = ("primary_median_cm", "bed_median_cm", "log_score", "cdf")
    official = {key: float(scores[key][0]) for key in fields}
    np.testing.assert_allclose(list(official.values()), [primary["quantiles_cm"][2], repeat["quantiles_cm"][2],
                               repeat["log_density_per_log_cm"], 1.-repeat["prob_ge_100cm"]],
                               rtol=1.e-9, atol=1.e-8)
    np.testing.assert_allclose(summaries["primary"]["quantiles_cm"][1:4], expected["lm_quartiles_cm"],
                               rtol=1.e-9, atol=1.e-8)
    regional = summaries["primary"]["mean_log_cm"]
    site = summaries["primary_plus_local"]["mean_log_cm"]
    decomposition = dict(log_observed_over_regional_geometric_mean=float(LOG_T-regional),
                         expected_correlated_log_residual=site-regional,
                         log_observed_minus_expected_site=float(LOG_T-site))
    return dict(posterior_sha256=expected["posterior_sha256"], n=len(data.xy),
                components=len(posterior.weights), support=float(geometry.support),
                lm_in_training=index is not None, scoring_routine=official, **detail,
                laws=summaries, log_decomposition=decomposition)


def run(path):
    rows = comparison.verify(path)
    _, tables = comparison.prepare()
    index, target, difference = locate(tables)
    result = dict(status="post hoc", comparison_sha256=lm.digest(path.read_bytes()),
                  protocol_sha256=comparison.PROTOCOL, engine_sha256=comparison.ENGINE,
                  lm_csv_line=284, lm_zero_based_sorted_index=index, xy_laea_km=target.xy[0].tolist(),
                  position_roundtrip_m=difference, probabilities=[.025, .25, .5, .75, .975], scenarios={})
    for name, location in (("omit", None), ("section", index)):
        print("Checking", name, flush=True)
        result["scenarios"][name] = check_scenario(name, tables[name][1], rows[name], target, location)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    comparison.put(args.output, run(args.comparison))
    print("Checked both training editions and recovered primary and preserved-bed laws")
