"""Pairwise refinements of archived finite-ray union probabilities at fixed distances."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular import geometry as geo
from .enco_filters import STUDIES
from .enco_radial_study import spatial_laws
from .enco_tail import archived, cases
from .enco_vent import DISTANCES, contrast_points
from .enco_vent_pairs import (
    LABELS, LEFT, N, TOL, check, complements, difference, directions, probabilities, standardize,
)
from .enco_vent_study import ARCHIVED, check_archive, coefficient_groups


PRIOR = STUDIES/"enco-vent"
RINGS = np.array([[0., .1], [0., 1.], [1., 3.], [3., 10.]])
FACTORS = np.array([1., 2.])
BLOCK = 1024


def radial_contrasts(values):
    """Reorder one value per point, yielding one row per distance pair and bearing."""
    table = values.reshape(len(DISTANCES), N, -1)
    lo, hi = np.searchsorted(DISTANCES, RINGS).T
    np.testing.assert_array_equal(DISTANCES[lo], RINGS[:, 0])
    np.testing.assert_array_equal(DISTANCES[hi], RINGS[:, 1])
    return table[hi]-table[lo]


def integrate(field, domain):
    """Evaluate all 232 conditions across surveys, reusing the covariance per group."""
    xy = contrast_points(domain)
    law, axis = field.continuation, field.axis
    trends, basis = {}, {}
    grid = (len(RINGS), len(FACTORS))
    totals = np.full((*grid, len(LABELS), 2), -np.inf)
    substitutions, uses_opposing = [np.zeros(grid, int) for _ in range(2)]
    largest = np.zeros(grid)
    min_sd = np.full(len(RINGS), np.inf)
    seen = 0
    for design, shapes, w, beta, cov in coefficient_groups(law, field):
        keep = w > 0.
        if not keep.any():
            continue
        if design[0] not in trends:
            trend = geo.transported_mean(xy, axis, design[0], law)
            trends[design[0]] = radial_contrasts(trend.T)
        if design not in basis:
            basis[design] = radial_contrasts(geo.basis(xy, axis, *design, "wrapped", law))
        coeff = basis[design]
        tri = np.linalg.cholesky(cov)
        shapes, w, beta = shapes[keep], w[keep], beta[keep]
        seen += len(w)
        logw = np.log(w)
        for i in range(len(RINGS)):
            sd, minus, plus = directions(coeff[i]@tri)
            min_sd[i] = min(min_sd[i], sd.min())
            shift = trends[design[0]][i][:, shapes].T+beta@coeff[i].T
            for start in range(0, len(w), BLOCK):
                sl = slice(start, start+BLOCK)
                n = len(w[sl])
                mu = shift[sl][None, :, :]-np.log(FACTORS)[:, None, None]
                z = standardize(mu.reshape(-1, N), sd)
                value, selected, n_tails, excess = probabilities(z, minus, plus)
                largest[i] = np.maximum(largest[i], excess)
                substitutions[i] += n_tails.reshape(len(FACTORS), n).sum(axis=1)
                uses_opposing[i] += ((selected >> N) != 0).reshape(len(FACTORS), n).sum(axis=1)
                terms = value.reshape(len(FACTORS), n, len(LABELS), 2)+logw[sl][None, :, None, None]
                totals[i] = np.logaddexp(totals[i], logsumexp(terms, axis=1))
    if seen != (field.weights > 0.).sum() or not np.isfinite(min_sd).all():
        raise ArithmeticError("Missing active components or finite contrast deviations")
    # Avoid normalizing a nearly certain event by direct subtraction of close numbers.
    total = logsumexp(np.log(field.weights[field.weights > 0.]))
    totals -= total
    results = check(complements(totals[..., 0], totals[..., 1]))
    return results, substitutions, uses_opposing, largest, min_sd, seen


def category(lo, hi):
    if lo > .5+TOL:
        return "above"
    if hi < .5-TOL:
        return "below"
    return "unresolved"


def summarize(metadata, calculation, direct, tiny):
    values, tails, has_opposing, excess, min_sd, seen = calculation
    rows = []
    for i, (a, b) in enumerate(RINGS):
        for j, factor in enumerate(FACTORS):
            lp, lq = values[i, j].T
            v = np.exp(lp)
            key = a, b, factor
            old = direct.loc[key]
            if old["mode"] != metadata["mode"]:
                raise ValueError("Changed continuation in reference table")
            abs_error = np.max(np.abs(v[:2]-np.array([old.any_lower, old.any_upper])))
            if abs_error > TOL:
                raise ArithmeticError("Earlier marginal endpoints do not agree")
            relative_log_error = np.nan
            if key in tiny.index:
                control = tiny.loc[key]
                logs = np.array([control.log_any_lower, control.log_any_upper])
                relative_log_error = np.max(np.abs(lp[:2]-logs)/(1.+np.abs(logs)))
                if not np.isfinite(relative_log_error) or relative_log_error > TOL:
                    raise ArithmeticError("Earlier log-domain endpoints do not agree")
            row = dict(**metadata, inner_km=a, outer_km=b, factor=factor, active=seen,
                       pairs=len(LEFT)*seen, substituted=tails[i, j], opposing_in_tree=has_opposing[i, j],
                       clip_error_bound=excess[i, j], min_sd=min_sd[i], marginal_error=abs_error,
                       small_log_error=relative_log_error)
            for k, name in enumerate(LABELS):
                row[name] = v[k]
                row["log_"+name] = lp[k]
                row["log_complement_"+name] = lq[k]
            for m, name in enumerate(("marginal", "adjacent", "full")):
                lower, upper = 2*m, 2*m+1
                row[name+"_decision"] = category(v[lower], v[upper])
                # Choose the smaller scale for the difference of two similar tails.
                if lp[lower] <= lq[upper]:
                    gap = difference(lp[upper], lp[lower])
                else:
                    gap = difference(lq[lower], lq[upper])
                row[name+"_width"] = np.exp(gap)
                row[name+"_log_width"] = gap
            rows.append(row)
    return pd.DataFrame(rows)


def calculate(slug, record, expected, direct, tiny):
    regional, domain, _, report, _ = archived(record["folder"])
    data, meta = audited_data(record["path"])
    if (meta["input_sha256"] != expected.input_sha256 or report["input_sha256"] != expected.input_sha256
            or meta["vent_lonlat"] != report["vent_lonlat"] or len(data.xy) != expected.rows
            or report["artifacts_sha256"]["posterior.npz"] != expected.posterior_sha256):
        raise ValueError("Unexpected input or regional packet")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    law = spatial_laws(data.xy, domain)[0]
    checks = check_archive(regional, law, domain, expected.components)
    if checks["groups"] != expected.groups or checks["zero_weight_components"] != expected.zero_weight_components:
        raise ValueError("Archived covariance or weight support changed")
    key = dict(slug=slug, input_sha256=expected.input_sha256, posterior_sha256=expected.posterior_sha256,
               mode=regional.continuation.mode, components=expected.components)

    def baseline(table):
        chosen = table[(table.slug == slug) & (table.population == ARCHIVED)]
        return chosen.set_index(["inner_km", "outer_km", "factor"]).sort_index()

    return summarize(key, integrate(regional, domain), baseline(direct), baseline(tiny))


def digest():
    paths = [PRIOR/x for x in ("context.csv", "contrasts.csv.gz", "small-log.csv")]
    paths += [STUDIES/"enco-vent-pairs/design.md", Path(__file__), Path(geo.__file__)]
    paths += [Path(__file__).with_name(x+".py") for x in (
        "enco_vent_pairs", "enco_vent", "enco_vent_study", "enco_radial_study", "enco_tail")]
    return sha256(b"".join(sha256(x.read_bytes()).digest() for x in paths)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = args.output/"parts"/digest()
    out.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(PRIOR/"context.csv").set_index("slug")
    old = pd.read_csv(PRIOR/"contrasts.csv.gz")
    small = pd.read_csv(PRIOR/"small-log.csv")
    records = cases(args.root)
    if len(index) != 29 or not index.index.is_unique or set(index.index) != set(records):
        raise ValueError("Require the historical 29-case survey")
    tables = []
    for slug, expected in index.iterrows():
        path = out/(slug+".csv")
        if not args.resume or not path.is_file():
            start = process_time()
            result = calculate(slug, records[slug], expected, old, small)
            temp = path.with_suffix(".partial")
            result.to_csv(temp, index=False, float_format="%.16g")
            temp.replace(path)
            print(slug, "CPU s", process_time()-start, flush=True)
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        if (len(table) != len(FACTORS)*len(RINGS) or set(table.slug) != {slug}
                or set(table.input_sha256) != {expected.input_sha256}
                or set(table.posterior_sha256) != {expected.posterior_sha256}):
            raise ValueError("Inconsistent saved trial")
        tables.append(table)
    pd.concat(tables, ignore_index=True).to_csv(args.output/"unions.csv", index=False)


if __name__ == "__main__":
    main()
