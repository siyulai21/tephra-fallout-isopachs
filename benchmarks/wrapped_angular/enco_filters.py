"""Reconstruct both probability filters for a Gaussian point survey.

All masses refer to the complete, normalized point likelihood. Proposal and
refinement computations below are checks on idealized subset memberships.
There are no latent interval or upper-limit readings in this calculation.
"""

from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.regional import BedConditioner, screen
from .calibration_events import candidate_groups
from .enco_censored import CANDIDATES
from .enco_screen import condition_all, retained
from .enco_tail import archived


STUDIES = Path(__file__).resolve().parents[2] / "comparisons/wrapped-angular-covariance"
POPULATIONS = ("full", "prefix", "retained")
COVERAGE = .99999
FLOOR = 1.e-8


def membership(weights):
    """Return masks under the two point likelihood filters, in original component order."""
    w = np.asarray(weights, dtype=float)
    if (w.ndim != 1 or not np.isfinite(w).all() or np.any(w < 0.)
            or abs(w.sum()-1.) > 1.e-10):
        raise ValueError("Expected a normalized finite nonnegative point law")
    rank = np.argsort(-w)
    end = min(len(w), max(96, 1+np.searchsorted(np.cumsum(w[rank]), COVERAGE)))
    prefix = np.zeros(len(w), dtype=bool)
    prefix[rank[:end]] = True
    final = prefix.copy()
    final[prefix] = w[prefix] / w[rank[:end]].sum() > FLOOR
    return prefix, final


def accounting(weights):
    """Mass in each population and in both disjoint losses, summing small losses directly."""
    w = np.asarray(weights, dtype=float)
    prefix, final = membership(w)
    np.testing.assert_array_equal(final, retained(w))
    denom = fsum(w)
    p = fsum(w[prefix])/denom
    r = fsum(w[final])/denom
    first = fsum(w[~prefix])/denom
    second = fsum(w[prefix & ~final])/denom
    np.testing.assert_allclose([first+p, first+second+r], 1., rtol=0., atol=1.e-15)
    last = w[prefix].min()
    dropping = w[prefix & ~final]
    return dict(
        components=len(w), prefix_count=int(prefix.sum()), retained_count=int(final.sum()),
        first_lost_count=int((~prefix).sum()), second_lost_count=len(dropping),
        prefix_mass=p, retained_mass=r, first_lost_mass=first, second_lost_mass=second,
        second_loss_within_prefix=second/p, cumulative_lost_mass=first+second,
        shortfall_before_last=COVERAGE-(p-last/denom), excess_after_last=p-COVERAGE,
        last_prefix_weight=last/denom, next_weight=w[~prefix].max(initial=0.)/denom,
        smallest_kept_in_prefix=w[final].min()/(denom*p),
        largest_removed_in_prefix=dropping.max(initial=0.)/(denom*p),
    )


def stage_mass(row, population):
    if population not in POPULATIONS:
        raise ValueError("Unrecognized population")
    return 1. if population == "full" else row[population+"_mass"]


def restrict(lower, upper, omitted):
    """Restrict a full probability bracket to a subset of mass 1−omitted."""
    if not (0. <= lower <= upper <= 1. and 0. <= omitted < 1.):
        raise ValueError("Expected probability limits and a positive retained mass")
    return max(0., lower-omitted)/(1.-omitted), min(1., upper/(1.-omitted))


def confirm_filters(data, latitude, mode, weights):
    """Recompute the production screen and BedConditioner likelihoods separately.

    Compute the latter only on the proposed analytic prefix, then check the
    prefix matches the production screen exactly. Check all weights by total
    variation as tiny point likelihoods may underflow in linear space.
    """
    if data.censored.any():
        raise ValueError("Point observations required")
    d = data.canonical()
    prefix, final = membership(weights)
    estimates, scores = [], np.full(len(weights), np.nan)
    bed = BedConditioner(d)
    offset = 0
    for gid, (means, gram, noise, prior, weight, effective) in enumerate(candidate_groups(d, latitude, mode)):
        if effective != mode:
            raise ValueError("Changed continuation")
        estimates.append(screen(d, means, gram, noise)+prior+np.log(weight))
        for j in np.flatnonzero(prefix[offset:offset+len(prior)]):
            logz = bed.evaluate(gid, gram, means[j], noise)["logz"]
            scores[offset+j] = logz+np.log(weight)+prior[j]
        offset += len(prior)
    full = np.concatenate(estimates)
    original = np.exp(full-logsumexp(full))
    ordering = np.argsort(-original)
    stop = min(len(full), max(96, 1+np.searchsorted(original[ordering].cumsum(), COVERAGE)))
    selected = ordering[:stop]
    np.testing.assert_array_equal(np.sort(selected), np.flatnonzero(prefix))
    np.testing.assert_array_equal(np.isfinite(scores), prefix)
    second = np.exp(scores[selected]-logsumexp(scores[selected]))
    np.testing.assert_array_equal(second > FLOOR, final[selected])
    tv_first = .5*np.abs(weights/weights.sum()-original/original.sum()).sum()
    tv_second = .5*np.abs(weights[selected]/weights[selected].sum()-second/second.sum()).sum()
    if max(tv_first, tv_second) > 1.e-8:
        raise ArithmeticError("Point likelihood reconstruction mismatch")
    return dict(screen_total_variation=tv_first, refinement_total_variation=tv_second)


def study_filters(record):
    """Check archived identities and both corrected point laws."""
    slug = record["slug"]
    data, meta = audited_data(record["path"])
    reference, domain, _, report, _ = archived(record["folder"])
    fit = report["fit"]
    identity = meta["input_sha256"]
    if data.censored.any() or report["input_sha256"] != identity or meta["vent_lonlat"] != report["vent_lonlat"]:
        raise ValueError("Original Gaussian survey required")
    np.testing.assert_array_equal(fit["training_rows"], data.row_ids)
    checks = pd.read_csv(STUDIES / "enco-censored/bounded-surveys.csv").set_index(["slug", "mode"])
    wedge = pd.read_csv(STUDIES / "enco-tail/point-wedges.csv").set_index("slug").loc[slug]
    result = []
    for mode in (reference.continuation.mode, *CANDIDATES):
        check = checks.loc[(slug, mode)]
        if (check.input_sha256 != identity or check.rows != len(data.xy)
                or check.minima_as_points != data.reported_minimum.sum()):
            raise ValueError("Changed reported point data")
        full, logw = condition_all(data, domain, mode)
        w = full.weights
        if not np.isfinite(logw).all() or check.components != len(w):
            raise ArithmeticError("Prior or log weights changed")
        del full
        counts = accounting(w)
        diagnostics = confirm_filters(data, meta["vent_lonlat"][1], mode, w)
        if (min(counts["shortfall_before_last"], counts["excess_after_last"]) <= 1.e-12
                or counts["last_prefix_weight"] <= counts["next_weight"]
                or not counts["largest_removed_in_prefix"] < FLOOR < counts["smallest_kept_in_prefix"]):
            raise ArithmeticError("Investigate a borderline filter decision")
        archived_error = np.nan
        if mode == reference.continuation.mode:
            for key, expected in (("proposed", len(w)), ("refined", counts["prefix_count"]),
                                  ("retained", counts["retained_count"])):
                if fit[key] != expected:
                    raise ValueError("Archived retention count changed")
            if (wedge.input_sha256 != identity or wedge["mode"] != mode
                    or wedge.retained_components != counts["retained_count"]):
                raise ValueError("Archived point audit changed")
            np.testing.assert_allclose(
                [fit["screen_mass_retained"], wedge.retained_mass],
                [counts["prefix_mass"], counts["retained_mass"]], rtol=0., atol=1.e-11)
            selected = w[retained(w)]
            expected, actual = np.sort(reference.weights), np.sort(selected/selected.sum())
            np.testing.assert_allclose(actual, expected, rtol=2.e-8, atol=0.)
            archived_error = np.max(np.abs(expected-actual))
        if slug == "mocho-enco":
            previous = pd.read_csv(STUDIES / "enco-tail/enco-screen.csv")
            old = previous[(previous["mode"] == mode) & (previous.population == "retained")]
            np.testing.assert_array_equal(old.components, [counts["retained_count"]]*2)
            np.testing.assert_allclose(old.posterior_mass, counts["retained_mass"], rtol=0., atol=1.e-11)
        print(slug, mode, counts["prefix_count"], counts["retained_count"], diagnostics, flush=True)
        result.append(dict(slug=slug, input_sha256=identity, mode=mode, **counts, **diagnostics,
                           archived_max_weight_error=archived_error))
    return pd.DataFrame(result)


def main():
    import argparse
    from .enco_tail import cases
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=("mocho-enco", "vesuvius-pollena-472"), required=True)
    args = parser.parse_args()
    rows = study_filters(cases(args.root)[args.case])
    args.output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output / "filters.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    main()
