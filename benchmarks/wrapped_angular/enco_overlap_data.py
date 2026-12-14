"""Unscreened matched Gaussian likelihoods for the normalization comparison."""

from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
from time import process_time

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular import geometry as geo
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES
from . import calibration_events as schur
from .enco_convex import distribution
from .enco_envelope import mesh
from .enco_filters import STUDIES
from .enco_huilo import pair_brackets
from .enco_huilo_study import HISTORY
from .enco_interpolation import vertices, weights
from .enco_overlap import LOG_TOL, TOL
from .enco_rearrangement_study import DIGEST, SLUG
from .enco_tail import archived
from .enco_tilt import grouped
from .partial_exposure import groups_for


SURVEYS = {
    SLUG: (DIGEST, "530010d9df6167cb9d58a8e10c11666a2d1e1f1462efa2cf9b7db443e45b2f97", 42, 0, 1),
    **HISTORY,
}
DISK = (SLUG, "mocho-huilo")
SHAPES = 882
GROUPS = 256
POINT, LOW64, HIGH64, LOW256, HIGH256, REF = range(6)
NAMES = ("point", "lower64", "upper64", "lower256", "upper256", "order128")


def discrepancy(a, b, tol=TOL):
    error = float(np.max(np.abs(a-b), initial=0.))
    if not np.isfinite(error) or error > tol:
        raise ArithmeticError(f"Absolute error {error} above {tol}")
    return error


def survey(record):
    slug = record["slug"]
    digest, packet, rows, intervals, minima = SURVEYS[slug]
    data, meta = audited_data(record["path"])
    field, domain, _, report, _ = archived(record["folder"])
    law = field.continuation
    n = 0 if slug == SLUG else 2
    names = report["artifacts_sha256"]
    if (meta["input_sha256"] != digest or report["input_sha256"] != digest
            or names["posterior.npz"] != packet or meta["vent_lonlat"] != report["vent_lonlat"]
            or field.axis != domain.axis_scale or field.covariance != "wrapped"
            or law.mode != geo.CROSSWIND_POLAR or law.support != 0.
            or len(data.xy) != rows or data.censored.sum() != n or data.interval.sum() != intervals
            or data.reported_minimum.sum() != minima or np.any(data.lower_censored & ~data.interval)
            or not np.isfinite(data.log_sd).all()):
        raise ValueError("Different survey, likelihood, geometry or posterior packet")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    old = pd.read_csv(STUDIES/"enco-tail/posterior-tails.csv")
    table = old[old.slug == slug]
    if (len(table) != 2 or set(table.input_sha256) != {digest} or set(table.posterior_sha256) != {packet}
            or set(table.earth_integrals_sha256) != {names["earth-integrals.json"]}):
        raise ValueError("Packet does not match the historical inventory")
    normalized = replace(law, mode=geo.NORMALIZED_TRANSPORT)
    discrepancies = []
    for target in (law, normalized):
        fresh = geo.Continuation.from_training(target.mode, data.xy, domain.axis_scale)
        if fresh.mode != target.mode or fresh.support != 0.:
            raise ValueError("Unexpected active directional basis")
        discrepancy(target.inner_radius_km, fresh.inner_radius_km, 1.e-10)
        discrepancies.append(discrepancy(np.array(target.upwind_variance), fresh.upwind_variance, 1.e-10))
    if not np.isfinite(law.log_shape_prior).all() or law.log_shape_prior.shape != (SHAPES,):
        raise ArithmeticError("The registered three surveys require positive label priors")
    np.testing.assert_array_equal(law.log_shape_prior, normalized.log_shape_prior)
    slots = len(field.weights)
    if (slots != (8192 if n else report["fit"]["retained"]) or np.any(field.weights <= 0.)
            or not np.isfinite(field.weights).all() or abs(field.weights.sum()-1.) > 1.e-12):
        raise ValueError("Incomplete historical packet")
    np.testing.assert_array_equal(np.sort(np.concatenate([x.index for x in field.groups])), np.arange(slots))
    header = dict(slug=slug, input_sha256=digest, posterior_sha256=packet,
                  earth_integrals_sha256=names["earth-integrals.json"], rows=rows, bounded=n,
                  intervals=intervals, minima=minima, inner_radius_km=law.inner_radius_km,
                  angular_discrepancy=max(discrepancies), slots=slots)
    return data, domain, field, normalized, header


def match(field, gid, group, assignments):
    """Check saved full-reading covariances independently of any label screen."""
    complete = group.C-group.T.T@group.T
    count, largest, residual, violation = 0, 0., 0., 0.
    for stored in field.groups:
        if stored.design != group.design:
            continue
        delta = np.max(np.abs(stored.covariance-complete))
        if delta > 1.e-9:
            continue
        i, j = stored.index, stored.shape
        if (not np.isfinite(delta) or len(j) == 0 or np.any(assignments[i] >= 0)
                or j.min() < 0 or j.max() >= SHAPES):
            raise ValueError("Ambiguous or invalid covariance match")
        assignments[i, 0], assignments[i, 1] = gid, j
        count += len(i)
        largest = max(largest, delta)
        change = stored.beta-group.b[j]
        if len(group.T):
            # A stored draw has the same conditional covariance for every
            # completion. Check existence of its two latent readings separately.
            z, _, rank, _ = np.linalg.lstsq(group.T.T, change.T, rcond=None)
            if rank != len(group.T):
                raise ArithmeticError("Nonunique latent reading reconstruction")
            y = group.mu[j]+z.T@group.H.T
            violation = max(violation, np.max(group.lo-y), np.max(y-group.hi))
            if not np.isfinite(y).all() or violation > TOL:
                raise ArithmeticError("Infeasible stored completion")
            change = change-z.T@group.T
        residual = max(residual, discrepancy(change, 0.))
    return dict(slots=count, stored_covariance_error=largest, stored_mean_error=residual,
                stored_event_violation=violation)


def reference(data, law, group, other):
    """Separate Schur conditioning, retaining the same archived geometry and CDF transform."""
    if (other.scale, other.amplitude, other.power) != group.design or not np.all(other.basis[:, 0] == 4.):
        raise ValueError("A label or the common intercept changed")
    if data.censored.any():
        score, lo, hi, lp, rho = schur.conditional(data, other.mean, other.gram, other.independent)
        components = schur.Components(None, None, lo, hi, lp, rho, law.mode, len(score))
        direct = schur.bivariate(schur.pair_coordinates(components), 128)
        pair = pair_brackets(group.mu, group.H, group.lo, group.hi)
    else:
        score = schur.gaussian_block(data, other.mean, other.gram, other.independent)[0]
        pair = np.zeros((len(score), 4))
        direct = np.zeros(len(score))
    base = score+law.log_shape_prior+np.log(other.prior)+.5*(~data.censored).sum()*np.log(2.*np.pi)
    point_error = discrepancy(group.loga, base, LOG_TOL)
    over = np.max(direct[:, None]-pair[:, [1, 3]])
    under = np.max(pair[:, [0, 2]]-direct[:, None])
    if not np.isfinite(direct).all() or max(over, under) > LOG_TOL:
        raise ArithmeticError(f"Investigate component event excess {over} or shortfall {under}")
    values = np.column_stack((np.zeros(len(score)), pair, direct))+group.loga[:, None]
    return values, dict(point_error=point_error, reference_excess=over, reference_shortfall=under)


def identities(p, q, a, b):
    """Check conditional means, all covariance blocks, point evidence and the fixed priors."""
    if (p.design != q.design or a.prior != b.prior or p.loga.shape != (SHAPES,)
            or a.independent != b.independent or p.C[0, 0] <= 0.):
        raise ValueError("Unmatched likelihoods")
    np.testing.assert_array_equal(p.lo, q.lo)
    np.testing.assert_array_equal(p.hi, q.hi)
    reach, e, _ = np.asarray(geo.SHAPES).T
    u = np.tile(p.design[0]*(1.-np.sqrt(1.-e**2))/(4.*reach*(1.-e)), 3)
    delta = u*np.sqrt(p.C[0, 0])
    cov = max(discrepancy(x, y) for x, y in (
        (p.C, q.C), (p.T, q.T), (p.H, q.H), (a.basis, b.basis), (a.gram, b.gram)))
    eigen = np.linalg.eigvalsh(p.C)
    if (eigen[0] <= 0. or eigen[-1] > 1.+1.e-12 or not np.isfinite(delta).all()
            or np.any(delta < 0.) or np.any(np.diag(p.H) <= 0.)):
        raise ArithmeticError("Unexpected Gaussian precision, displacement or innovation")
    shifted = q.b.copy()
    shifted[:, 0] -= u
    checks = dict(
        transport_error=discrepancy(a.mean-4.*u[:, None], b.mean),
        covariance_error=cov, min_eigen=eigen[0], max_eigen=eigen[-1],
        coefficient_error=discrepancy(p.b-u[:, None]*p.C[:, 0], shifted),
        event_mean_error=discrepancy(p.mu-u[:, None]*(p.H@p.T[:, 0]), q.mu),
        evidence_error=discrepancy(p.loga-u*p.b[:, 0]-.5*u*u*(1.-p.C[0, 0]), q.loga, LOG_TOL),
    )
    return delta, checks


@dataclass
class Integrals:
    """2112 vertex sums before applying the reading event to the denominator."""

    grid: object
    law: object
    previous: tuple = ()
    error: float = 0.

    def evaluate(self, g):
        if not self.previous or self.previous[0] != g.design[0]:
            self.mass, direct, err, _ = weights(self.grid, g.design[0], self.law, 4)
            if self.mass.shape != (2112, SHAPES) or not np.isfinite(self.mass).all():
                raise ValueError("Expected finite positive integrated masses over the complete disk")
            self.error = max(self.error, err, discrepancy(logsumexp(self.mass, axis=0), direct))
        if self.previous != g.design:
            self.c, self.d, _ = vertices(self.grid, g.design, self.law, 64)
            self.previous = g.design
        top, _ = distribution(self.mass, self.c, self.d, g.b, np.zeros_like(g.b), g.C)
        return logsumexp(top, axis=0)+g.loga


def evaluate(record):
    """Visit every label with no preliminary screen or archived mixture weights."""
    start = process_time()
    data, domain, field, normalized, head = survey(record)
    slug = record["slug"]
    d = data.canonical()
    laws = field.continuation, normalized
    logs = np.full((2, GROUPS, SHAPES, len(NAMES)), np.nan)
    shifts = np.full((GROUPS, SHAPES), np.nan)
    top = np.full_like(shifts, np.nan)
    assigned = np.full((len(field.weights), 2), -1, dtype="<i8")
    grid = mesh(domain, normalized.inner_radius_km, 1)
    if len(grid.area) != 2048 or not np.all(grid.area > 0.):
        raise ArithmeticError("Incomplete disk")
    discrepancy(grid.area.sum()/(np.pi*domain.rho_max**2), 1.)
    disk = Integrals(grid, normalized) if slug in DISK else None
    settings = list(product(geo.SCALES, GEOMETRIES, geo.NOISES, ARCHIVES))
    streams = [grouped(data, domain, law) for law in laws]
    streams.extend(groups_for(d, domain.axis_scale, law) for law in laws)
    checks = []
    for gid, (p, q, a, b, setting) in enumerate(zip(*streams, settings, strict=True)):
        scale, geometry, noise, (fraction, length, prior) = setting
        if any((x.scale, x.amplitude, x.power, x.noise, x.fraction, x.length, x.prior)
               != (scale, *geometry, noise, fraction, length, prior) for x in (a, b)):
            raise ValueError("Unexpected group order")
        shifts[gid], errors = identities(p, q, a, b)
        packet = match(field, gid, p, assigned)
        row = dict(slug=slug, group=gid, scale_km=scale, amplitude=geometry[0], power=geometry[1],
                   noise=noise, fraction=fraction, length=length, prior=prior,
                   shift_min=shifts[gid].min(), shift_max=shifts[gid].max(), **packet, **errors)
        for k, (group, other, law, tag) in enumerate(zip((p, q), (a, b), laws, ("p", "q"), strict=True)):
            sub, errors = reference(d, law, group, other)
            logs[k, gid] = sub
            row.update({tag+"_"+key: val for key, val in errors.items()})
            row.update({tag+"_log_"+key: val for key, val in zip(NAMES, logsumexp(sub, axis=0), strict=True)})
        if disk is not None:
            top[gid] = disk.evaluate(q)
            row["q_log_mean_numerator_upper"] = logsumexp(top[gid])
        checks.append(row)
        if (gid+1) % 64 == 0:
            print(slug, "groups", gid+1, "CPU s", process_time()-start, flush=True)
    if (len(checks) != GROUPS or not np.isfinite(logs).all() or not np.isfinite(shifts).all()
            or (disk is not None and not np.isfinite(top).all()) or np.any(assigned < 0)):
        raise ArithmeticError("Missing posterior component, vertex or archive row")
    assignment = sha256(assigned.tobytes()).hexdigest()
    if head["bounded"]:
        old = pd.read_csv(STUDIES/"enco-huilo/checks.csv")
        prior = old[old.slug == slug].iloc[0]
        if assignment != prior.assignment_hash or prior.assignments != len(assigned):
            raise ArithmeticError("Independent covariance reconstruction failed")
    head.update(assignment_sha256=assignment, components=shifts.size, area_km2=grid.area.sum(),
                mass_error=disk.error if disk else None, cpu_s=process_time()-start)
    return logs, shifts, top, head, checks
