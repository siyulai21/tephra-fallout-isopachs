"""Conditional whole-volume tail ceilings with the 24,678 and 16,368 historical prefixes.

The calculation keeps the complete label prior and integrates the joint event
anew. Earlier exclusions have probability ceiling one, not weight zero. See
comparisons/wrapped-angular-covariance/enco-convex-events/design.md.
"""

import argparse
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
import scipy
from scipy.special import logsumexp

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.geometry import CROSSWIND_POLAR
from .enco_convex import (
    LOG_TOL, TOL, coefficient_box, component_bounds, distribution, innovation_mean, maximum, original_weights,
)
from .enco_envelope import basis_ranges, mesh
from .enco_ep import plan
from .enco_filters import STUDIES
from .enco_huilo import annular_log_masses, original_transport, pair_brackets
from .enco_huilo_study import HISTORY, LAWS, identities, independent, restore
from .enco_interpolation import vertices
from .enco_moments import thresholds
from .enco_tail import archived, cases
from .enco_tilt import grouped


EXACT = LAWS[:-1]
PREVIOUS = STUDIES/"enco-huilo"
DIGESTS = {
    "checks": "8eb1cfd331e5da4b36adc87daa8819c223c2dfe12852216ecdcee21dc7546857",
    "populations": "6ad30242603b9b91d34e4f6ceb84c078e47fd7b588af6cfc14440a1f0b92335f",
}


def controls(slug):
    previous = {}
    for name, digest in DIGESTS.items():
        path = PREVIOUS/(name+".csv")
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Two-reading numerical receipts changed")
        df = pd.read_csv(path)
        previous[name] = df[df.slug == slug]
    checks, pop = previous["checks"], previous["populations"]
    digest, packet, *_ = HISTORY[slug]
    if (len(checks) != 1 or set(checks.input_sha256) != {digest} or checks.posterior_sha256.item() != packet
            or tuple(pop.population) != LAWS or set(pop.input_sha256) != {digest}):
        raise ValueError("Inconsistent previous receipt identity")
    return checks.iloc[0], pop.set_index("population").loc[list(EXACT)]


def prepare(slug, record, check):
    digest, packet, n, intervals, minima = HISTORY[slug]
    data, metadata = audited_data(record["path"])
    field, domain, _, report, _ = archived(record["folder"])
    if (slug != record["slug"] or report["input_sha256"] != digest or metadata["input_sha256"] != digest
            or metadata["vent_lonlat"] != report["vent_lonlat"] or not np.isclose(field.axis, domain.axis_scale)
            or report["artifacts_sha256"]["posterior.npz"] != packet or field.covariance != "wrapped"
            or len(data.xy) != n or data.censored.sum() != 2 or data.interval.sum() != intervals
            or data.reported_minimum.sum() != minima or field.continuation.mode != CROSSWIND_POLAR):
        raise ValueError("Require the historical exact two-reading inputs")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    work = restore(plan(data, domain.vent_latitude, CROSSWIND_POLAR), field)
    membership, _, verified = identities(work, field, report)
    for key in ("assignment_hash", "assignments", "refined", "retained", "zero_weights"):
        if verified[key] != check[key]:
            raise ValueError("Historical selection or occupancy changed")
    return work, domain, membership, verified


def component_table(category, event, group, grid, geometry, levels):
    """Condition the retained labels only, with one row per distinct prior label."""
    selected = np.flatnonzero(category >= 2)
    mass = event[selected]
    k = len(selected)
    if not k:
        return None
    regular, corners, c, d, centre, half = geometry
    latent = group.mu[selected], group.H, group.T, group.lo, group.hi
    tilted = annular_log_masses(grid, regular, c, d, group.b[selected], group.C, selected, event=latent)
    log_integral = logsumexp(tilted, axis=0)
    # Even if a conditional mean is unresolved its event weight remains in the
    # denominator. A zero upper event mass makes its conditional law irrelevant.
    resolved = np.isfinite(mass[:, 0])
    active = selected[resolved]
    all_rows = (k, len(levels))
    ceilings = dict(tilted=np.minimum(0., (log_integral-mass[:, 0])[:, None]-np.log(levels)))
    checks = dict(unresolved=int((~resolved).sum()), fallback=0, capped=0, shift_gap=np.nan, entropy_radius=np.nan)
    if len(active):
        shift = innovation_mean(group.mu[active], group.H, group.lo, group.hi, mass[resolved])
        b, radius = coefficient_box(group.b[active], group.T, shift)
        checks.update(fallback=int(shift.fallback.sum()), capped=int(shift.capped.sum()),
                      shift_gap=(shift.upper-shift.lower).max(), entropy_radius=shift.radius.max())
    for kind in ("cells", "vertices"):
        if len(active):
            if kind == "cells":
                base = regular[:, active]+np.log(grid.area*1.e-5)[:, None]
                logmass, sd = distribution(base, c, d, b, radius, group.C)
            else:
                logmass, sd = distribution(corners[:, active], centre, half, b, radius, group.C)
            methods = component_bounds(logmass, sd, levels)
        else:
            methods = {key: np.zeros((0, len(levels))) for key in
                       ("first", "orders", "chord50", "chord25", "tangent50", "tangent25", "combined50", "combined25")}
        for method, result in methods.items():
            # An unresolved label gets probability ceiling one. Its chord
            # contributes no information about a crossing, hence lower zero.
            values = np.full(all_rows, -np.inf if method.startswith("chord") else 0.)
            values[resolved] = result
            ceilings[f"{kind}_{method}"] = values
    ceilings["combined"] = np.minimum.reduce(
        [ceilings["tilted"], ceilings["cells_combined25"], ceilings["vertices_combined25"]])
    if any(np.isnan(x).any() or (x > TOL).any() for x in ceilings.values()):
        raise ArithmeticError("Invalid per-label probability ceiling")
    return log_integral, ceilings, checks


def evaluate(work, domain, membership):
    """Pass through the complete prior in its original covariance and shape order."""
    law = work.continuation
    levels = thresholds(domain)
    grid = mesh(domain, law.inner_radius_km, 1)
    if len(grid.area) != 2048 or len(grid.edges)*grid.count != 2112:
        raise ValueError("Unexpected disk mesh")
    diagnostic, label_bounds, contributions = [], {}, []
    # Columns contain log prior times point likelihood, then the same plus
    # log event lower, upper and order-128 reference probabilities.
    evidence = np.full((*membership.shape, 4), np.nan)
    previous = None
    for i, group in enumerate(grouped(work.data, domain, law)):
        category = membership[i]
        event = pair_brackets(group.mu, group.H, group.lo, group.hi)[:, 2:]
        reference = independent(work, i, group)
        gap = max(0., (event[:, 0]-reference).max(), (reference-event[:, 1]).max())
        if gap > LOG_TOL or not np.isfinite(reference).all():
            raise ArithmeticError("Order-128 check failed")
        evidence[i, :, 0] = group.loga
        evidence[i, :, 1:3] = group.loga[:, None]+event
        evidence[i, :, 3] = group.loga+reference
        if previous is None or group.design[0] != previous[0]:
            regular = original_transport(grid, group.design[0], law)
            vertex, error = original_weights(grid, group.design[0], law)
        if previous != group.design:
            c, d = basis_ranges(grid, group.design, law)
            centre, half, _ = vertices(grid, group.design, law, 64)
            previous = group.design
        geometry = regular, vertex, c, d, centre, half
        panel = component_table(category, event, group, grid, geometry, levels)
        checks = dict(unresolved=0, fallback=0, capped=0, shift_gap=np.nan, entropy_radius=np.nan)
        if panel is not None:
            integrals, ceilings, checks = panel
            contributions.append(integrals)
            for method, outcome in ceilings.items():
                label_bounds.setdefault(method, []).append(outcome)
        diagnostic.append(dict(group=i, retained=int((category >= 2).sum()), occupied=int((category == 3).sum()),
                               log_gap=(event[:, 1]-event[:, 0]).max(), log_excursion=gap,
                               mass_error=error, **checks))
    if np.isnan(evidence).any() or np.isposinf(evidence).any() or len(diagnostic) != 256:
        raise ArithmeticError("Incomplete prior")
    values = {method: np.vstack(outcome) for method, outcome in label_bounds.items()}
    if len(values) != 18 or any(x.shape != ((membership >= 2).sum(), len(levels)) for x in values.values()):
        raise ArithmeticError("Incomplete probability comparison")
    return evidence, np.concatenate(contributions), values, diagnostic, levels


def prefix_markov(i, membership, evidence, previous, levels):
    """Best available earlier Markov upper, allowing any later exact restriction."""
    upper = np.ones(len(levels))
    for k in range(max(i, 1), len(EXACT)):
        keep = membership >= k
        lost = (membership >= i) & ~keep
        log_keep = logsumexp(evidence[keep, 1])
        log_drop = logsumexp(evidence[lost, 2])
        delta = np.exp(log_drop-np.logaddexp(log_drop, log_keep))
        # Account for decimal serialization of the previous upper.
        u = previous.loc[EXACT[k], "best_upper_km3"]*(1.+1.e-12)
        if not np.isfinite(u) or u <= 0. or not 0. <= delta <= 1.:
            raise ArithmeticError("Missing or invalid earlier Markov bound")
        upper = np.minimum(upper, delta+(1.-delta)*np.minimum(1., u/levels))
    return upper


def summarize(membership, evidence, integrals, values, previous, levels):
    """Use the same evidence intervals in every tail calculation."""
    normalizer = logsumexp(evidence[:, :, 0])
    included = membership >= 2
    groups = membership[included]
    population, outcomes, decisions = [], [], []
    for i, law in enumerate(EXACT):
        mask = membership >= i
        before = mask & ~included
        selected = groups >= i
        reference = previous.loc[law]
        logs = logsumexp(evidence[mask], axis=0)
        recorded = [reference.log_evidence_lower, reference.log_evidence_upper, reference.log_evidence_order128]
        np.testing.assert_allclose(logs[1:]-normalizer, recorded, atol=TOL, rtol=0.)
        if mask.sum() != reference.components or mask.sum() != selected.sum()+before.sum():
            raise ArithmeticError("Non-nested or incomplete population")
        upper = np.nan
        if i >= 2:
            point = evidence[included, 0][selected]
            upper = np.exp(logsumexp(integrals[selected]+point)-logs[1])
            np.testing.assert_allclose(np.log(upper), np.log(reference.upper_2048_km3), rtol=0., atol=TOL)
        # All earlier exclusions have the same probability ceiling one, so their
        # evidence intervals can be added before sorting with no loss of sharpness.
        chunk = evidence[included, 1:3][selected]
        if before.any():
            chunk = np.vstack((logsumexp(evidence[before, 1:3], axis=0), chunk))
        low, high = chunk.T
        log_drop = logsumexp(evidence[before, 2])
        omitted = np.exp(log_drop-np.logaddexp(log_drop, logsumexp(evidence[included, 1][selected])))
        population.append(dict(population=law, components=mask.sum(), unit_ceiling=before.sum(),
                               analyzed=selected.sum(), excluded_upper=omitted, tilted_upper_km3=upper,
                               log_lower=logs[1]-normalizer, log_upper=logs[2]-normalizer, log_ref=logs[3]-normalizer))
        earlier = prefix_markov(i, membership, evidence, previous, levels)
        for j, threshold in enumerate(levels):
            all_methods = {}
            for method, table in values.items():
                is_chord = "_chord" in method
                column = table[selected, j]
                missing = np.isneginf(column).sum() if is_chord else 0
                if before.any():
                    column = np.r_[0., column]
                result = maximum(low, high, column)
                all_methods[method] = result.log_upper
                outcomes.append(dict(population=law, threshold_km3=threshold, method=method,
                                     target="implicit-ceiling chord" if is_chord else "probability ceiling",
                                     log_robust=result.log_upper, log_simple=result.log_simple,
                                     robust=np.exp(result.log_upper), simple=np.exp(result.log_simple),
                                     prefix_blocks=result.prefix, unresolved_chords=missing))
            for kind in ("cells", "vertices"):
                get = [all_methods[kind+"_"+name] for name in
                       ("chord50", "chord25", "combined25", "combined50", "orders", "first")]
                if any(x > y+TOL for x, y in zip(get, get[1:])):
                    raise ArithmeticError("Invalid moment or score-grid ordering")
            final = all_methods["combined"]
            if any(final > v+TOL for k, v in all_methods.items() if "_chord" not in k):
                raise ArithmeticError("Combined bound exceeds a control")
            best = min(earlier[j], np.exp(final))
            verdict = "at most" if best < .025-TOL else "unresolved"
            decisions.append(dict(population=law, threshold_km3=threshold, earlier_markov=earlier[j],
                                  label_tilted=np.exp(all_methods["tilted"]),
                                  cells=np.exp(all_methods["cells_combined25"]),
                                  vertices=np.exp(all_methods["vertices_combined25"]),
                                  combined=np.exp(final), best=best, percentile_975=verdict))
    return dict(populations=population, bounds=outcomes, decisions=decisions)


def signature(slug):
    """Only reuse completed surveys made with the same inputs and numerical sources."""
    paths = [Path(__file__), STUDIES/"enco-convex-events/design.md"]
    sources = ["benchmarks.wrapped_angular."+name for name in (
        "enco_convex", "enco_huilo", "enco_huilo_study", "enco_ep", "enco_moments", "enco_envelope",
        "enco_interpolation", "enco_rearrangement", "enco_tail", "enco_tilt", "enco_censored",
        "partial_exposure", "calibration_events", "sector_probability")]
    sources.extend("src.empirical_isopach."+name for name in (
        "core.audit", "core.earth", "core.observations", "core.likelihood", "models.wrapped_angular.geometry",
        "models.wrapped_angular.regional", "models.wrapped_angular.batched", "models.wrapped_angular.conditioning"))
    paths.extend(Path(import_module(name).__file__) for name in sources)
    params = (slug, HISTORY[slug], DIGESTS, np.__version__, pd.__version__, scipy.__version__)
    return sha256(repr(params).encode()+b"".join(sha256(p.read_bytes()).digest() for p in paths)).hexdigest()


def save(path, code, membership, evidence, integrals, values, diagnostic, levels):
    """Keep native-order arrays for independent reaggregation, apart from portable summary tables."""
    path.parent.mkdir(exist_ok=True, parents=True)
    groups = pd.DataFrame(diagnostic).to_records(index=False)
    if groups.dtype.hasobject:
        raise TypeError("Require numerical group diagnostics")
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, code=code, membership=membership, evidence=evidence, integrals=integrals,
                        levels=levels, groups=groups, **values)
    receipt = path.with_suffix(".partial.sha256")
    receipt.write_text(sha256(tmp.read_bytes()).hexdigest()+"\n", encoding="ascii")
    tmp.replace(path)
    receipt.replace(path.with_suffix(".sha256"))


def load(path, code, membership, levels):
    """Validate the survey signature, membership, thresholds and every byte before reuse."""
    if sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise ValueError("Changed survey checkpoint")
    with np.load(path, allow_pickle=False) as stored:
        if (str(stored["code"]) != code or not np.array_equal(stored["membership"], membership)
                or not np.array_equal(stored["levels"], levels)):
            raise ValueError("Different study inputs or code")
        fields = ("code", "membership", "evidence", "integrals", "levels", "groups")
        values = {k: stored[k] for k in stored.files if k not in fields}
        groups = pd.DataFrame.from_records(stored["groups"]).to_dict("records")
        return stored["evidence"], stored["integrals"], values, groups


def run(slug, record, folder, *, resume=False):
    check, previous = controls(slug)
    work, domain, membership, verified = prepare(slug, record, check)
    path = folder/(slug+".npz")
    code = signature(slug)
    if resume and path.is_file() and path.with_suffix(".sha256").is_file():
        levels = thresholds(domain)
        evidence, integrals, values, diagnostic = load(path, code, membership, levels)
    else:
        evidence, integrals, values, diagnostic, levels = evaluate(work, domain, membership)
        if signature(slug) != code:
            raise ValueError("Numerical sources changed during the survey")
        save(path, code, membership, evidence, integrals, values, diagnostic, levels)
    result = summarize(membership, evidence, integrals, values, previous, levels)
    result.update(groups=diagnostic, checks=[verified])
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    records = cases(args.root)
    tables = {}
    for slug, (digest, packet, *_) in HISTORY.items():
        start = process_time()
        result = run(slug, records[slug], args.output/"parts", resume=args.resume)
        print(slug, "CPU s", process_time()-start, flush=True)
        for name, rows in result.items():
            items = [dict(slug=slug, input_sha256=digest, posterior_sha256=packet, **x) for x in rows]
            block = pd.DataFrame(items)
            block.to_csv(args.output/"parts"/(slug+"-"+name+".csv"), index=False, float_format="%.15g")
            tables.setdefault(name, []).append(block)
    for name, blocks in tables.items():
        pd.concat(blocks, ignore_index=True).to_csv(args.output/(name+".csv"), index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
