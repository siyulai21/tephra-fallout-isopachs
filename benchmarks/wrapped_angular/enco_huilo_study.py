"""Separate exact restricted and stored laws for the two bounded-reading pairs."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular import regional
from src.empirical_isopach.models.wrapped_angular.geometry import CROSSWIND_POLAR, SHAPES
from . import calibration_events
from .enco_censored import event_box
from .enco_envelope import basis_ranges, mesh
from .enco_ep import Plan, plan, posterior
from .enco_filters import STUDIES
from .enco_huilo import (
    LOG_TOL, TOL, annular_log_masses, mass_range, occupied_counts, original_transport, pair_brackets,
)
from .enco_pirehueico import verify
from .enco_tail import archived, cases
from .enco_tilt import grouped, make_sectors, sector_terms
from .partial_exposure import groups_for


HISTORY = {
    "mocho-huilo": ("c55fbe30fd7dfaf456b6d2806b54431a97af37c5b130a024dd52c8de7ef87290",
                    "14e00ad52f22795735e2fd5c5237bc4625aa3089209f7887c7b1531f1ea432e7", 37, 1, 0),
    "sakurajima-satsuma": ("05995867ad4e2cc3478724eda7120afa776ad728e9a04e68c03ef7cc9456a293",
                           "ea9027d627487cf8a30dae0fa6d1dc3559445d44de4873185ddbb01be2b0f3f5", 57, 0, 5),
}
EXCLUSION = ("first-screen", "weight-floor", "no-positive-draw", "occupied")
LAWS = ("full", "prefix", "retained", "occupied", "stored")
POINT, ORIGINAL, L64, U64, L256, U256, DIRECT, VOLUME = range(8)
LEVELS = (0, 1)


def restore(work, field):
    """Rebuild the proposal using the archived angular state before checking identities.

    The historical projection can differ from coordinate reconstruction in
    the last few decimals of the sixteen angular variances. They enter both
    the shape priors and the mean. Recompute all blocks and the prefix under
    the saved state, and require unchanged selected identities and order.
    """
    old, new = field.continuation, work.continuation
    if (field.axis != work.axis or old.mode != new.mode or old.support != new.support
            or abs(old.inner_radius_km-new.inner_radius_km) > 1.e-10):
        raise ValueError("The archived survey geometry changed")
    np.testing.assert_allclose(old.upwind_variance, new.upwind_variance, rtol=0., atol=1.e-10)
    if old == new:
        return work
    blocks = list(groups_for(work.data, work.axis, old))
    scores = np.asarray([regional.screen(work.data, g.mean, g.gram, g.independent)
                         + old.log_shape_prior+np.log(g.prior) for g in blocks])
    p = np.exp(scores.ravel()-logsumexp(scores))
    order = np.argsort(-p)
    end = max(96, 1+np.searchsorted(p[order].cumsum(), .99999))
    selected = np.column_stack(np.unravel_index(order[:end], scores.shape))
    np.testing.assert_array_equal(selected, work.selected)
    return Plan(work.data, work.axis, old, blocks, selected)


def identities(work, field, report):
    """Require the exact packet reconstruction before splitting the label sets."""
    membership, draws, receipt = verify(work, field, report)
    w = field.weights
    if not np.isfinite(w).all() or np.any(w < 0.):
        raise ArithmeticError("Invalid packet weights")
    np.testing.assert_allclose(w.sum(), 1., atol=1.e-12, rtol=0.)
    if np.any(w == 0.):
        # Only needed if a complete Sobol row was assigned zero weight.
        fitted = posterior(work)
        assignments = np.asarray([p[:2] for p in fitted.parts], dtype="<i8")
        if sha256(assignments.tobytes()).hexdigest() != receipt["assignment_hash"]:
            raise ValueError("Unstable component identities")
        membership, draws = occupied_counts(membership, assignments, w)
    receipt["zero_weights"] = int(np.sum(w == 0.))
    if (membership.shape != (256, 882) or len(w) != 8192 or draws.sum() != np.sum(w > 0.)
            or np.sum(membership >= 1) != receipt["refined"] or np.sum(membership >= 2) != receipt["retained"]):
        raise ValueError("Invalid label sets")
    return membership, draws, receipt


def independent(work, gid, g):
    """Evaluate the calibration integral after a separate Schur conditioning."""
    d, group = work.data, work.groups[gid]
    if (group.scale, group.amplitude, group.power) != g.design:
        raise ValueError("Group order changed")
    score, lo, hi, lp, rho = calibration_events.conditional(d, group.mean, group.gram, group.independent)
    base = score+work.continuation.log_shape_prior+np.log(group.prior)
    base += .5*np.sum(~d.censored)*np.log(2.*np.pi)
    np.testing.assert_allclose(g.loga, base, atol=LOG_TOL, rtol=0.)
    panel = calibration_events.Components(base, None, lo, hi, lp, rho, CROSSWIND_POLAR, len(score))
    return calibration_events.bivariate(calibration_events.pair_coordinates(panel), 128)


def evidence(data, domain, work, membership):
    """Replay the 256-subdivision numerator and bound the exact evidence anew."""
    logs = np.full((*membership.shape, 8), np.nan)
    peaks = [None]*len(EXCLUSION)
    previous = None
    over, under, worst = -np.inf, -np.inf, -np.inf
    for gid, g in enumerate(grouped(data, domain, work.continuation)):
        previous_event = event_box(g.mu, g.H, g.lo, g.hi)
        intervals = pair_brackets(g.mu, g.H, g.lo, g.hi)
        direct = independent(work, gid, g)
        over = max(over, np.max(direct-intervals[:, 3]))
        under = max(under, np.max(intervals[:, 2]-direct))
        worst = max(worst, np.max(np.maximum(previous_event.log_floor-intervals[:, 3],
                                             intervals[:, 2]-previous_event.log_ceiling)))
        if not np.isfinite(direct).all() or max(over, under, worst) > LOG_TOL:
            raise ArithmeticError(f"Investigate group {gid} event probabilities {over}, {under}, {worst}")
        if previous != g.design:
            sectors = make_sectors(g.design, work.continuation, domain, 256)
            previous = g.design
        terms, _, _ = sector_terms(g, sectors)
        volume = logsumexp(terms.reshape(-1, sectors.widths, len(g.loga)).max(axis=1), axis=0)
        logs[gid, :, POINT] = g.loga
        logs[gid, :, ORIGINAL] = g.loga+previous_event.log_ceiling
        logs[gid, :, L64:U256+1] = g.loga[:, None]+intervals
        logs[gid, :, DIRECT] = g.loga+direct
        logs[gid, :, VOLUME] = volume
        for label in np.unique(membership[gid]):
            chosen = np.flatnonzero(membership[gid] == label)
            block = terms[:, chosen]
            r, j = np.unravel_index(np.argmax(block), block.shape)
            if peaks[label] is None or peaks[label][0] < block[r, j]:
                peaks[label] = (block[r, j], gid, chosen[j], sectors.regions[r])
    if np.isnan(logs).any() or np.isposinf(logs).any():
        raise ArithmeticError("Missing or infinite evidence")
    return logs, peaks, dict(direct_log_excess=over, direct_log_shortfall=under, previous_log_crossing=worst)


def disk(data, domain, field, membership, level):
    """Use common disk transport and basis boxes for the restricted and stored laws."""
    law = field.continuation
    grid = mesh(domain, law.inner_radius_km, level)
    if len(grid.area) != (512, 2048)[level]:
        raise ValueError("Changed disk mesh")
    previous = None
    # Four rows respectively prefix, retained, occupied, stored.
    sums = np.full((4, len(grid.edges)-1), -np.inf)
    archive = {}
    for group in field.groups:
        archive.setdefault(group.design, []).append(group)
    for gid, g in enumerate(grouped(data, domain, law)):
        if previous is None or g.design[0] != previous[0]:
            base = original_transport(grid, g.design[0], law)
        if previous != g.design:
            c, d = basis_ranges(grid, g.design, law)
            previous = g.design
            for stored in archive.pop(g.design, ()):
                weights = field.weights[stored.index]
                keep = weights > 0.
                if not np.any(keep):
                    continue
                values = annular_log_masses(grid, base, c, d, stored.beta[keep],
                                             stored.covariance, stored.shape[keep])
                sums[3] = np.logaddexp(sums[3], logsumexp(values+np.log(weights[keep]), axis=1))
        chosen = np.flatnonzero(membership[gid] >= 1)
        if not len(chosen):
            continue
        event = g.mu[chosen], g.H, g.T, g.lo, g.hi
        values = annular_log_masses(grid, base, c, d, g.b[chosen], g.C, chosen, event=event)
        values += g.loga[chosen]
        for j in range(3):
            keep = membership[gid, chosen] >= j+1
            if keep.any():
                sums[j] = np.logaddexp(sums[j], logsumexp(values[:, keep], axis=1))
    if archive or not np.isfinite(sums).all():
        raise ArithmeticError("Missing stored groups or nonfinite disk mass")
    return sums, grid


def category_table(logs, groups, peaks, membership, draws):
    """Each numerator contribution is divided by the complete event upper bound."""
    all_rows = logsumexp(logs, axis=(0, 1))
    rows = []
    for j, label in enumerate(EXCLUSION):
        mask = membership == j
        here = logsumexp(logs[mask], axis=0)
        rest = logsumexp(logs[~mask], axis=0)
        small, large = mass_range(here[[L256, U256]], rest[[L256, U256]])
        actual = np.exp(here[DIRECT]-all_rows[DIRECT])
        if not small-TOL <= actual <= large+TOL:
            raise ArithmeticError("Category probability escaped its bracket")
        row = dict(category=label, components=mask.sum(), positive_draws=draws[mask].sum(),
                   mass_lower=small, mass_order128=actual, mass_upper=large,
                   original_floor_km3=np.exp(here[VOLUME]-all_rows[ORIGINAL]),
                   floor_km3=np.exp(here[VOLUME]-all_rows[U256]))
        if mask.any():
            term, gid, i, sector = peaks[j]
            reach, e, angle = SHAPES[i % len(SHAPES)]
            row.update(lead_group=gid, lead_shape=i, scale_km=groups[gid].scale, reach_km=reach,
                       eccentricity=e, bearing_deg=np.rad2deg(angle), **vars(sector),
                       lead_floor_km3=np.exp(term-all_rows[U256]))
        rows.append(row)
    return rows


def population_tables(logs, membership, disks):
    """The point and event weights of every restricted law are recomputed here."""
    total = logsumexp(logs, axis=(0, 1))
    rows, annuli = [], []
    for j, law in enumerate(LAWS):
        row = dict(population=law)
        den = 0.
        if law != "stored":
            mask = membership >= j
            here = logsumexp(logs[mask], axis=0)
            rest = logsumexp(logs[~mask], axis=0)
            lost_lo, lost_hi = mass_range(rest[[L256, U256]], here[[L256, U256]])
            lost = np.exp(rest[DIRECT]-total[DIRECT])
            if not lost_lo-TOL <= lost <= lost_hi+TOL:
                raise ArithmeticError("Omitted mass escaped its bracket")
            # Normalize all log evidences by the same full point evidence.
            row.update(components=mask.sum(), lost_lower=lost_lo, lost_order128=lost, lost_upper=lost_hi,
                       log_evidence_lower64=here[L64]-total[POINT], log_evidence_upper64=here[U64]-total[POINT],
                       log_evidence_lower=here[L256]-total[POINT], log_evidence_upper=here[U256]-total[POINT],
                       log_evidence_order128=here[DIRECT]-total[POINT],
                       lower_km3=np.exp(here[VOLUME]-here[U256]))
            den = here[L256]
        if law != "full":
            for level, (sums, grid) in enumerate(disks):
                cells = len(grid.area)
                band = sums[j-1]-den
                row[f"upper_{cells}_km3"] = np.exp(logsumexp(band))
                if (law != "stored" and row["lower_km3"] > row[f"upper_{cells}_km3"]):
                    raise ArithmeticError("Whole-volume expectation bounds cross")
                for a, b, log_upper in zip(grid.edges[:-1], grid.edges[1:], band, strict=True):
                    annuli.append(dict(population=law, cells=cells, low_km=a, high_km=b,
                                      log_upper_km3=log_upper, upper_km3=np.exp(log_upper)))
            row["best_upper_km3"] = min(row["upper_512_km3"], row["upper_2048_km3"])
        rows.append(row)
    comparisons = []
    for i, earlier in enumerate(rows):
        for later in rows[i+1:]:
            ratio = earlier["lower_km3"]/later["best_upper_km3"]
            comparisons.append(dict(earlier=earlier["population"], later=later["population"],
                                    ratio_lower=ratio, strictly_larger=ratio > 1.))
    return rows, annuli, comparisons


def calculate(record):
    slug = record["slug"]
    digest, packet, n, intervals, minima = HISTORY[slug]
    data, meta = audited_data(record["path"])
    field, domain, _, report, _ = archived(record["folder"])
    if (report["input_sha256"] != digest or meta["input_sha256"] != digest
            or report["artifacts_sha256"]["posterior.npz"] != packet or not np.isclose(field.axis, domain.axis_scale)
            or field.covariance != "wrapped" or field.continuation.mode != CROSSWIND_POLAR
            or meta["vent_lonlat"] != report["vent_lonlat"] or len(data.xy) != n
            or data.censored.sum() != 2 or data.interval.sum() != intervals or data.reported_minimum.sum() != minima):
        raise ValueError("Different survey or packet")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    work = restore(plan(data, domain.vent_latitude, CROSSWIND_POLAR), field)
    membership, draws, check = identities(work, field, report)
    print(slug, "packet", check, flush=True)
    logs, peaks, accuracy = evidence(data, domain, work, membership)
    categories = category_table(logs, work.groups, peaks, membership, draws)
    prior = pd.read_csv(STUDIES/"enco-tilt/bounds.csv")
    reference = prior[(prior.slug == slug) & (prior["mode"] == CROSSWIND_POLAR) & (prior.cells == 256)].iloc[0]
    old = pd.read_csv(STUDIES/"enco-tail/posterior-tails.csv")
    grid_results = old[old.slug == slug]
    archived_screen = pd.read_csv(STUDIES/"calibration/screen/results.csv")
    screen = archived_screen[(archived_screen.survey == slug) & (archived_screen.context == "archive")
                             & (archived_screen.effective == CROSSWIND_POLAR)]
    if (reference.input_sha256 != digest or set(grid_results.input_sha256) != {digest}
            or set(grid_results.posterior_sha256) != {packet} or len(grid_results) != 2
            or len(screen) != 1 or screen.input_sha256.item() != digest
            or screen.screen_selected.item() != check["refined"]):
        raise ValueError("Historical controls do not match this survey")
    full = logsumexp(logs, axis=(0, 1))
    former = full[ORIGINAL]-full[POINT]
    original_floor = np.exp(full[VOLUME]-full[ORIGINAL])
    np.testing.assert_allclose(former, reference.log_event_ceiling, atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(original_floor, reference.best_floor_km3, atol=0., rtol=1.e-9)
    print(slug, "sector floor", original_floor, flush=True)
    disks = []
    for level in LEVELS:
        sums, grid = disk(data, domain, field, membership, level)
        disks.append((sums, grid))
        print(slug, "integrated", len(grid.area), "cells", flush=True)
    results, annuli, comparisons = population_tables(logs, membership, disks)
    np.testing.assert_allclose(results[1]["lost_order128"], screen.actual_loss.item(), atol=1.e-12, rtol=1.e-8)
    np.testing.assert_allclose(results[0]["lower_km3"], sum(x["floor_km3"] for x in categories), rtol=1.e-12)
    if grid_results.expectation_km3.max() > results[4]["best_upper_km3"]*(1.+TOL):
        raise ArithmeticError("Investigate stored Gaussian grid discrepancy")
    evidence_change = full[U256]-full[ORIGINAL]
    receipt = dict(posterior_sha256=packet, **check, **accuracy,
                   previous_log_event_upper=former, previous_floor_km3=original_floor,
                   log_event_upper_change=evidence_change, grid_min_km3=grid_results.expectation_km3.min(),
                   grid_max_km3=grid_results.expectation_km3.max(), area_km2=disks[-1][1].area.sum())
    return dict(checks=[receipt], categories=categories, populations=results, annuli=annuli, comparisons=comparisons)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    records = cases(args.root)
    tables = {}
    for slug, (digest, *_) in HISTORY.items():
        start = process_time()
        result = calculate(records[slug])
        print(slug, "CPU s", process_time()-start, flush=True)
        for name, rows in result.items():
            table = pd.DataFrame([dict(slug=slug, input_sha256=digest, **row) for row in rows])
            # Also preserve a complete single-survey checkpoint as a diagnostic.
            subset = args.output/"parts"/slug
            subset.mkdir(parents=True, exist_ok=True)
            table.to_csv(subset/(name+".csv"), index=False, float_format="%.15g")
            tables.setdefault(name, []).append(table)
    for name, items in tables.items():
        pd.concat(items, ignore_index=True).to_csv(args.output/(name+".csv"), index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
