"""All-label original-transport conditioning for five fixed regional probes."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from . import calibration_marginal_sites as marginal
from . import enco_joint_limits as archive
from . import enco_residual_study as history
from .enco_joint_gaussian import Limits, event_box
from .enco_overlap import TOL, LOG_TOL
from .enco_overlap_data import (
    GROUPS, SHAPES, SLUG, POINT, LOW64, HIGH64, LOW256, HIGH256, REF,
    discrepancy, geo, match, survey,
)
from .enco_tilt import grouped
from .partial_exposure import groups_for

SUFFIX = 1.e-6
MAX_KEEP = 32768
BEFORE = {
    "analytic.csv": "813a144873a6a49cb5eaa9b2aa58dbdf748f3cb89e40f1309aa16b0f82033200",
    "earlier-sources.csv": "6de7b05073cd28f3892ec27996c0377688aedad8d4c395fa7b70036050b87f08",
    "earlier-summary.csv": "dd877281628139bd695a3dfbd82c04b18c5736825cfdff304dfa27ba2ba3a7b4",
    "earlier.csv": "6f99e3d75168cff0bed583e475725207202110c00934ce2b9d5d0a8c6c49f9ab",
}


def inputs(earlier, modules):
    records, version, tables = history.inventory()
    data = archive.archive()
    if tuple(data) != tuple(history.SURVEYS):
        raise ValueError("Unexpected surveys or order")
    ledger = archive.BASE/"enco-residual/sources.csv"
    if records != history.read_table(ledger).to_dict("records"):
        raise ValueError("Different earlier numerical source")
    for k, v in BEFORE.items():
        if sha256((earlier/k).read_bytes()).hexdigest() != v:
            raise ValueError("Missing marginal-only comparison")
    if archive.load(earlier/"earlier-sources.csv")[-1]["sha256"] != sha256(Path(archive.__file__).read_bytes()).hexdigest():
        raise ValueError("Changed initial comparison")
    identities = [Path(x.__file__) for x in (marginal, archive, *modules)]
    paths = [ledger, *archive.INPUTS, Path(__file__), *identities]
    for path in paths:
        records.append(dict(path=path.resolve().relative_to(archive.ROOT).as_posix(),
                            sha256=sha256(path.read_bytes()).hexdigest()))
    if len({r["path"] for r in records}) != len(records):
        raise ValueError("Repeated inputs")
    return records, version, tables, data


def locations(data, domain, field, registered):
    sites, values = registered
    if archive.ROLES != marginal.ROLES or archive.CUTS != marginal.CUTS:
        raise ValueError("Changed marginal roles or thresholds")
    xy, check = marginal.locations(data, domain.vent_latitude)
    largest_position = 0.
    for x, y in zip(sites, check, strict=True):
        for key, value in y.items():
            if key == "role" or value is None or key == "row":
                if ("" if value is None else str(value)) != x[key]:
                    raise ValueError("Changed control row or role")
            else:
                largest_position = max(largest_position, discrepancy(float(x[key]), value))
    previous = lambda value: np.array([[float(values[a, t][0][value]) for t in archive.CUTS]
                                       for a in archive.ROLES])
    cut, packet = previous("log_threshold_cm"), previous("packet")
    reconstructed, cdf, checks = marginal.packet_cdf(field, xy)
    if checks["packet_variance_floors"] or checks["packet_zero_weights"]:
        raise ValueError("Unexpected clipped or inactive packet variance or weight")
    checks.update(position_error=largest_position, threshold_error=discrepancy(reconstructed, cut),
                  packet_error=discrepancy(cdf, packet))
    return xy, cut, packet, checks


def covariance(value):
    v = np.diag(value)
    if not (np.isfinite(value).all() and (v > 0.).all()
            and np.allclose(value, value.T, rtol=0., atol=1.e-12)):
        raise ValueError("Invalid probe covariance")
    sd = np.sqrt(v)
    return sd, value/(sd[:, None]*sd[None, :])


@dataclass
class Projection:
    mean: np.ndarray
    residual: np.ndarray
    loading: np.ndarray
    x: np.ndarray
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    ah: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    event: Limits

    def subset(self, ids):
        return Projection(self.mean[ids], self.residual, self.loading,
                          self.x[ids], self.a, self.b, self.c, self.ah,
                          self.lo[ids], self.hi[ids],
                          Limits(self.event.low[ids], self.event.high[ids]))


def project(mean, residual, loading, cut, lo, hi, mu, factor):
    """Use negative forecasts, original readings and independent residuals only in H."""
    n, probes = mean.shape
    events = factor.shape[0]
    if (events not in (0, 2) or residual.shape != (probes, probes)
            or loading.shape != (probes, events) or len(cut) != probes):
        raise ValueError("Invalid projection dimensions")
    shared = loading@loading.T
    sx, a = covariance(shared+residual)
    _, ah = covariance(shared+np.diag(np.diag(residual)))
    x = (mean[:, :, None]-cut)/sx[None, :, None]
    if not np.isfinite(x).all():
        raise ArithmeticError("Nonfinite forecast cutoffs")
    if not events:
        ones = np.ones(n)
        empty = np.empty((n, 0))
        return Projection(mean, residual, loading, x, a, factor, loading, ah, empty, empty,
                          Limits(ones, ones))
    sy, b = covariance(factor@factor.T)
    c = -(loading@factor.T)/(sx[:, None]*sy[None, :])
    lower, upper = (lo-mu)/sy, (hi-mu)/sy
    event = event_box(lower, upper, b[0, 1])
    return Projection(mean, residual, loading, x, a, b, c, ah, lower, upper, event)


def verify(data, other, drift, probe, group, law, mean, residual, loading):
    """Verify point and full conditional moments by solving the observation covariance."""
    x = np.flatnonzero(~data.censored)
    y = np.flatnonzero(data.censored)
    k = other.gram+np.diag(data.log_sd**2+other.independent**2+1.e-9)
    cross = other.basis@probe.T
    prior = probe@probe.T
    k0 = k[np.ix_(x, x)]
    signs, det = np.linalg.slogdet(k0)
    if signs != 1.:
        raise ArithmeticError("Nonpositive determinant")
    target = data.log_value[x]-other.mean[:, x]
    solutions = np.linalg.solve(k0, target.T)
    score = (law.log_shape_prior+np.log(other.prior)
             -.5*(det+np.sum(target*solutions.T, axis=1)))
    right = np.column_stack((cross[x], k[np.ix_(x, y)]))
    partial = np.linalg.solve(k0, right)
    total = np.linalg.solve(k, cross)
    predicted = drift+solutions.T@cross[x]
    event = other.mean[:, y]+solutions.T@right[:, len(probe):]
    before = prior-cross[x].T@partial[:, :len(probe)]
    after = prior-cross.T@total
    event_cov = k[np.ix_(y, y)]-k[np.ix_(y, x)]@partial[:, len(probe):]
    response = cross[y]-k[np.ix_(y, x)]@partial[:, :len(probe)]
    z = np.linspace(-.65, .45, len(y))
    complete = np.broadcast_to(data.log_value, other.mean.shape).copy()
    complete[:, y] = event+group.H@z
    full = drift+(complete-other.mean)@total
    return dict(score_error=discrepancy(group.loga, score, LOG_TOL),
                point_mean_error=discrepancy(mean, predicted),
                event_mean_error=discrepancy(group.mu, event),
                event_cov_error=discrepancy(group.H@group.H.T, event_cov),
                probe_cov_error=discrepancy(before, residual+loading@loading.T),
                full_cov_error=discrepancy(after, residual),
                cross_error=discrepancy(group.H@loading.T, response),
                slope_error=discrepancy(loading.T, group.H.T@total[y]),
                full_mean_error=discrepancy(full, mean+loading@z))


def rank(logw, lower, upper, capped):
    """Rank by point times the bounded event upper. Keep all weights for evidence."""
    if (logw.ndim != 1 or logw.shape != lower.shape or lower.shape != upper.shape
            or not np.isfinite(logw).all() or not np.all((0. <= lower) & (lower <= upper) & (upper <= 1.))):
        raise ValueError("Invalid discrete law")
    log_density = logw-logsumexp(logw)
    with np.errstate(divide="ignore"):
        base, scores = log_density+np.log(lower), log_density+np.log(upper)
    down = float(min(1., np.exp(logsumexp(base))))
    up = float(min(1., np.exp(logsumexp(scores))))
    if not capped:
        if not (np.all(lower == 1.) and np.all(upper == 1.)):
            raise ValueError("The uncapped point-only archive must have unit event probability")
        down = up = 1.
    reserve = len(logw)*np.exp(-700.)
    if capped:
        down = max(0., down-reserve)
        up = min(1., up+reserve)
    if not 0. < down <= up <= 1.:
        raise ArithmeticError("Vacant or unresolved event evidence")
    order = np.lexsort((np.arange(len(logw)), -scores))
    # Exponentiate before any binary64 conversion and use a backwards
    # cumulative sum without subtracting near-unit terms.
    tails = np.r_[np.cumsum(np.exp(scores[order[::-1]].astype(np.longdouble)))[::-1], 0.]
    live = np.flatnonzero(tails <= SUFFIX*down)
    first = int(live[0]) if capped else len(logw)
    count = min(first, MAX_KEEP) if capped else len(logw)
    chosen = np.zeros(len(logw), dtype=bool)
    chosen[order[:count]] = True
    weight = np.exp(log_density)
    top = float(np.exp(logsumexp(scores[~chosen])))
    if count == 0 or abs(top-tails[count]) > TOL or abs(weight.sum()-1.) > 1.e-10:
        raise ArithmeticError("Unreliable cumulative weight")
    raw = weight@lower
    discrepancy(raw, down)
    discrepancy(weight@upper, up)
    summary = dict(labels=len(logw), desired=first, retained=count, largest=int(order[0]),
                   lower=down, upper=up, omitted=top, omitted_fraction=top/down, tiny_reserve=reserve,
                   exceeds_goal=top/down > SUFFIX, point_underflows=int((weight == 0.).sum()),
                   ranking_sha256=sha256(order.astype("<i8").tobytes()).hexdigest())
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(order)+1)
    return weight, ranks, summary


def prepare(record, previous, version, tables, registered):
    """Recover the five forecast laws for every label including the omitted suffix."""
    slug = record["slug"]
    data, domain, field, _, head = survey(record)
    xy, cuts, observed, diagnostics = locations(data, domain, field, registered)
    groups = tables["groups"].set_index("group")
    saved = groups.loc[groups.slug == slug]
    header = tables["surveys"].set_index("slug").loc[slug]
    logs, _, audit = history.read_block(previous, record, version, header, saved)
    d = data.canonical()
    law = field.continuation
    streams = (grouped(data, domain, law), groups_for(d, domain.axis_scale, law))
    assigned = np.full((len(field.weights), 2), -1, dtype="<i8")
    rows, models = [], []
    for j, (g, h, old) in enumerate(zip(*streams, saved.itertuples(), strict=True)):
        if (g.design != (h.scale, h.amplitude, h.power) or
                (old.scale_km, old.amplitude, old.power, old.noise, old.fraction, old.length, old.prior)
                != (*g.design, h.noise, h.fraction, h.length, h.prior)):
            raise ValueError("Changed group order")
        drift = geo.transported_mean(xy, field.axis, h.scale, law)
        probe = geo.basis(xy, field.axis, *g.design, field.covariance, law)
        mean = drift+g.b@probe.T
        loading = probe@g.T.T
        residual = probe@(g.C-g.T.T@g.T)@probe.T
        discrepancy(residual, residual.T, 1.e-12)
        if np.min(np.diag(residual)) <= 1.e-12:
            raise ArithmeticError("Active variance floor")
        checks = verify(d, h, drift, probe, g, law, mean, residual, loading)
        models.append(project(mean, residual, loading, cuts, g.lo, g.hi, g.mu, g.H))
        rows.append(dict(slug=slug, group=j, **match(field, j, g, assigned), **checks,
                         score_archive_error=discrepancy(g.loga, logs[0, j, :, POINT], LOG_TOL),
                         min_conditional_variance=np.min(np.diag(residual))))
    assignment = sha256(assigned.tobytes()).hexdigest()
    if (len(models) != GROUPS or (assigned < 0).any() or assignment != header.assignment_sha256):
        raise ValueError("Changed historical assignment or incomplete labels")
    event = [state.event for state in models]
    point = logs[0, :, :, POINT].ravel()
    weights, ranks, info = rank(point, np.concatenate([v.low for v in event]),
                              np.concatenate([v.high for v in event]), slug != SLUG)
    den = logsumexp(point)
    for key, index in (("low64", LOW64), ("high64", HIGH64), ("low256", LOW256),
                       ("high256", HIGH256), ("order128", REF)):
        info[key] = np.exp(logsumexp(logs[0, :, :, index])-den)
    for suffix in ("64", "256"):
        if info["upper"]+TOL < info["low"+suffix] or info["lower"]-TOL > info["high"+suffix]:
            raise ArithmeticError("Disjoint bounded-event evidence")
    if not info["lower"]-TOL <= info["order128"] <= info["upper"]+TOL:
        raise ArithmeticError("Different event quadrature")
    objects = dict(xy=xy, cuts=cuts, observed=observed, models=models, field=field, assigned=assigned,
                   weights=weights.reshape(GROUPS, SHAPES), ranks=ranks.reshape(GROUPS, SHAPES))
    return objects, rows, dict(**head, **diagnostics, **audit, **info, assignment_sha256=assignment)
