"""Construct and cross-check all Campanian label laws for 21 fixed test readings."""

from itertools import product
from math import log, pi

import numpy as np
from scipy.special import logsumexp

from . import calibration_component_gaussian as gaussian
from . import calibration_kostenki_unscreened_gaussian as ensemble
from .calibration_component_interpolation import DIRECT, NU2, TOL, node
from .calibration_receipts import require
from .calibration_tilt import ANCHORS

geo = ensemble.geo


def verify(law, values, z, pm, em, tm, k, cross, margin, prior, noise2, broaden):
    """Direct linear solves, using original ordering of the bounded readings in this block."""
    n = len(values)
    p, e = k[:n, :n], k[:n, n:]
    sign, logdet = np.linalg.slogdet(p)
    require(sign == 1., "Invalid point determinant")
    delta = values+law.origin*z-pm
    alpha = np.linalg.solve(p, delta.T)
    event = np.linalg.solve(p, e)
    probes = np.linalg.solve(p, cross[:n])
    all_probes = np.linalg.solve(k, cross)
    joint_z = np.r_[z, np.zeros(len(k)-n)]
    checks = gaussian.check_curvature(k, cross, margin, joint_z, noise2)
    error = gaussian.discrepancy
    chosen = law.event+np.linspace(-.71, .68, len(k)-n)
    completed = np.column_stack((delta, chosen-em))
    estimate = law.expected+(chosen-law.event)@np.linalg.solve(law.covariance, law.response)
    checks.update(event_mean=error(law.event, em+alpha.T@e),
                  direction=error(law.direction, z@event),
                  covariance=error(law.covariance, k[n:, n:]-e.T@event),
                  mean=error(law.expected, tm+alpha.T@cross[:n]),
                  shift=error(law.shift, z@probes),
                  cross=error(law.response, cross[n:]-e.T@probes),
                  variance=error(law.variance, margin-np.sum(cross*all_probes, axis=0)),
                  full_shift=error(law.shift-law.direction@np.linalg.solve(law.covariance, law.response),
                                   joint_z@all_probes),
                  full_mean=error(estimate, tm+completed@all_probes),
                  floor_slack=float(law.variance.min()-noise2))
    require(checks["floor_slack"] >= -TOL, "Test-bed variance lost independent noise")
    check = []
    for u in ([node(i) for i in DIRECT] if broaden else [law.origin]):
        y = values+u*z-pm
        v = np.linalg.solve(p, y.T)
        ref = prior-.5*(logdet+n*log(2*pi)+np.sum(y*v.T, axis=1))
        check.append(error(law.likelihood(u), ref, log_values=True))
        error(law.event+(u-law.origin)*law.direction, em+v.T@e)
        error(law.expected+(u-law.origin)*law.shift, tm+v.T@cross[:n])
    checks["point_error"] = max(check)
    return checks


def build(data, shifted, means, target, matrix, probe, local, noise, fraction, prior, origin, broaden):
    n = len(data.xy)
    mask = np.isin(data.row_ids, shifted)
    p, e = np.flatnonzero(~data.censored), np.flatnonzero(data.censored)
    require(not np.any(data.censored & mask) and len(shifted) == int(mask.sum())
            and not np.any(data.lower_censored & ~data.interval)
            and local.shape == (n+len(probe),)*2 and np.allclose(np.diag(local), 1., atol=1.e-12, rtol=0.)
            and np.allclose(local, local.T, atol=1.e-12, rtol=0.), "Unexpected label covariance or rows")
    order = np.r_[p, e]
    variance, common = (1.-fraction)*noise**2, fraction*noise**2
    require(variance >= NU2-TOL and common >= 0., "Invalid bed noise")
    k = matrix@matrix.T+common*local[:n, :n]+np.diag(variance+data.log_sd**2+1.e-9)
    cross = matrix@probe.T+common*local[:n, n:]
    margin = np.sum(probe**2, axis=1)+noise**2
    # Reassemble all test and training variances with a single independent contraction.
    all_basis = np.vstack((matrix, probe))
    joint = all_basis@all_basis.T+common*local
    joint += np.diag(np.r_[variance+data.log_sd**2+1.e-9, np.full(len(probe), variance)])
    np.linalg.cholesky(joint)
    discrepancy = max(gaussian.discrepancy(k, joint[:n, :n]),
                      gaussian.discrepancy(cross, joint[:n, n:]),
                      gaussian.discrepancy(margin, joint.diagonal()[n:]))
    args = (data.log_value[p], mask[p].astype(float), means[:, p], means[:, e], target,
            k[np.ix_(order, order)], cross[order], margin, prior)
    law = gaussian.condition(*args, origin)
    checks = verify(law, *args, variance, broaden)
    lo = np.where(data.interval[e], data.log_value[e], -np.inf)
    hi = np.where(data.interval[e], data.interval_log_upper[e], data.log_value[e])
    model = gaussian.prepare(law, lo, hi, data.row_ids[e], broaden)
    checks.update(full_covariance=discrepancy, norm=model.norm, inflation=model.x,
                  order=" ".join(map(str, data.row_ids[e][model.order])))
    checks.update({name: int(np.sum(model.panel.choice == i)) for i, name in enumerate(ANCHORS)})
    return model, checks


def catalogue(train, sites, record, direct=None):
    require(direct is None or direct in DIRECT, "Unregistered node")
    broaden = direct is None
    origin = node(32 if broaden else direct)
    ref = record["fold"]["train_geometry"]
    axis = ref["axis"]
    continuation = geo.Continuation.from_training("crosswind-polar", train.xy, axis, train.xy)
    require(continuation.mode == ref["mode"] and continuation.inner_radius_km == ref["inner_radius_km"]
            and list(continuation.upwind_variance) == ref["upwind_variance"] and ref["support"] == 0.
            and ref["columns"] == 120, "Different training continuation")
    shape = ensemble.shapes(continuation)
    data = train.canonical()
    require(len(data.xy) == 130 and sites.shape == (21, 2) and len(record["shifted"]) == 25,
            "Changed geographic split")
    xy = np.vstack((data.xy, sites))
    physical = xy*[1./axis, axis]
    kernels = {l: geo.local_kernel(physical, physical, l) for _, l, _ in ensemble.ARCHIVES}
    groups = len(geo.SCALES)*len(ensemble.GEOMETRIES)*len(geo.NOISES)
    require(groups == 64 and abs(sum(w for _, _, w in ensemble.ARCHIVES)-1.) < 1.e-12,
            "Unexpected covariance prior")
    count, mass = 0, 0.
    for s in geo.SCALES:
        means = geo.transported_mean(data.xy, axis, s, continuation)
        target = geo.transported_mean(sites, axis, s, continuation)
        gaussian.discrepancy(np.column_stack((means, target)), geo.transported_mean(xy, axis, s, continuation))
        for amplitude, power in ensemble.GEOMETRIES:
            params = axis, s, amplitude, power, "wrapped", continuation
            matrix, probe = geo.basis(data.xy, *params), geo.basis(sites, *params)
            gaussian.discrepancy(np.vstack((matrix, probe)), geo.basis(xy, *params))
            for noise, (fraction, length, weight) in product(geo.NOISES, ensemble.ARCHIVES):
                # Equal normalization over scale, amplitude/power and noise.
                prior = shape+log(weight/groups)
                mass += float(np.exp(logsumexp(prior)))
                model, checks = build(data, record["shifted"], means, target, matrix, probe,
                                      kernels[length], noise, fraction, prior, origin, broaden)
                checks.update(group=count, scale=s, amplitude=amplitude, power=power, noise=noise,
                              fraction=fraction, length=length, group_prior=weight/groups)
                count += 1
                yield model, checks
    require(count == ensemble.GROUPS and abs(mass-1.) < 1.e-12, "Incomplete label support")
