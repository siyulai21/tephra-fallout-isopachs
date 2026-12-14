"""Vent classification and finite contrasts in 29 frozen regional surveys."""

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular import geometry as geo
from .enco_radial_prior import GEOMETRIES, REACHES, SCALES
from .enco_radial_study import HISTORY, spatial_laws, validate_prior
from .enco_tail import archived, cases
from .enco_vent import (
    BEARINGS, DISTANCES, FACTORS, INNER, OUTER, RAYS, TOL, classes, contrast_points,
    differences, discrepancy, finite, prior_weights, still_air,
)


PRIOR = "prior"
ARCHIVED = "archived"
DESIGNS = [(s, a, p) for s in SCALES for a, p in GEOMETRIES]
RAY_COLS = [f"ray_{j:02d}" for j in range(len(BEARINGS))]
STATS = RAY_COLS+["average", "any_lower", "any_upper"]
CLASSES = ["gradient", "maximum", "minimum"]


def check_archive(regional, law, domain, count):
    """Check validity of the represented finite Gaussian mixture before any use."""
    if regional.covariance != "wrapped" or not regional.groups or regional.continuation.mode != law.mode:
        raise ValueError("Only the original regional wrapped law is covered")
    saved = regional.continuation
    gap = discrepancy([regional.axis, saved.support, saved.inner_radius_km, *saved.upwind_variance],
                      np.array([domain.axis_scale, law.support, law.inner_radius_km, *law.upwind_variance]), 1.e-10)
    if (regional.weights.shape != (count,) or not np.isfinite(regional.weights).all()
            or (regional.weights < 0.).any()):
        raise ValueError("Incomplete or invalid mixture weights")
    total = discrepancy(regional.weights.sum(), 1., 1.e-12)
    k = 126 if law.support else 120
    n_shapes = 3*len(geo.SHAPES)
    symmetry = 0.
    pivots = []
    index = []
    for g in regional.groups:
        n = len(g.index)
        if (not n or g.design not in DESIGNS or g.index.shape != (n,) or g.shape.shape != (n,)
                or g.beta.shape != (n, k) or g.covariance.shape != (k, k)
                or not np.issubdtype(g.shape.dtype, np.integer) or not np.issubdtype(g.index.dtype, np.integer)
                or not np.isfinite(g.beta).all() or not np.isfinite(g.covariance).all()
                or (g.shape < 0).any() or (g.shape >= n_shapes).any()):
            raise ValueError("Invalid regional group")
        symmetry = max(symmetry, discrepancy(g.covariance, g.covariance.T, 1.e-12))
        factor = np.linalg.cholesky(g.covariance)
        if not np.isfinite(factor).all() or np.any(np.diag(factor) <= 0.):
            raise ArithmeticError("Singular or indefinite posterior covariance")
        pivots.append(np.diag(factor).min())
        index.append(g.index)
    np.testing.assert_array_equal(np.sort(np.concatenate(index)), np.arange(count))
    return dict(geometry_error=gap, weight_error=total, covariance_asymmetry=symmetry,
                min_cholesky_diagonal=min(pivots), groups=len(index), components=count,
                zero_weight_components=int(np.sum(regional.weights == 0.)))


def coefficient_groups(law, regional):
    if regional is None:
        # The conditional regional prior has no dependence on the sixteen
        # measurement and bed-noise settings at a given spatial geometry.
        w = prior_weights(law)/len(DESIGNS)
        for design in DESIGNS:
            yield design, np.arange(len(w)), w, None, None
    else:
        for g in regional.groups:
            yield g.design, g.shape, regional.weights[g.index], g.beta, g.covariance


def population(domain, law, regional=None):
    """One realization law. Preserve all radial scales, including zero-mass rows."""
    points = contrast_points(domain)
    axis = domain.axis_scale
    transport, cache = {}, {}
    if regional is not None:
        if law != regional.continuation:
            raise ValueError("The saved mixture must use its own exact continuation")
        axis = regional.axis
    rows = np.zeros((len(SCALES), 1+len(CLASSES)))
    contrasts = np.zeros((len(OUTER), len(FACTORS), len(STATS)))
    errors = []
    for design, shape, w, b, c in coefficient_groups(law, regional):
        scale = design[0]
        if scale not in transport:
            mean = geo.transported_mean(points, axis, scale, law)
            transport[scale] = differences(mean.T).T
        if design not in cache:
            basis = geo.basis(points, axis, *design, "wrapped", law)
            cache[design] = basis, differences(basis)
        rows[SCALES.index(scale)] += np.r_[w.sum(), w@classes(design, law, shape, b, c)]
        part, error = finite(transport[scale], *cache[design], shape, w, b, c)
        contrasts += part
        errors.append(error)
    discrepancy(rows[:, 0], rows[:, 1:].sum(axis=1), 1.e-12)
    discrepancy(rows[:, 0].sum(), 1., 1.e-12)
    if (np.any(contrasts < 0.) or np.any(contrasts > 1.+TOL)
            or np.any(contrasts[:, :, :len(RAYS)].max(axis=2) > contrasts[:, :, -2]+TOL)
            or np.any(contrasts[:, :, -1] > contrasts[:, :, :len(RAYS)].sum(axis=2)+TOL)):
        raise ArithmeticError("Unexpected ray mixture or union bracket")
    return rows, contrasts, transport, max(errors)


def tables(key, rows, contrasts):
    local = []
    for s, r in zip((*SCALES, 0.), np.vstack((rows, rows.sum(axis=0))), strict=True):
        conditional = r[1:]/r[0] if r[0] > 0. else np.full(len(CLASSES), np.nan)
        local.append(dict(**key, scale_km=s, mass=r[0], **dict(zip(CLASSES, conditional, strict=True))))
    finite_rows = []
    for i, (a, b) in enumerate(zip(INNER, OUTER, strict=True)):
        for j, f in enumerate(FACTORS):
            finite_rows.append(dict(**key, inner_km=DISTANCES[a], outer_km=DISTANCES[b], factor=f,
                                    **dict(zip(STATS, contrasts[i, j], strict=True))))
    return local, finite_rows


def survey(record, expected):
    slug = record["slug"]
    data, meta = audited_data(record["path"])
    regional, domain, _, report, _ = archived(record["folder"])
    if (meta["input_sha256"] != report["input_sha256"] or meta["vent_lonlat"] != report["vent_lonlat"]
            or expected.input_sha256 != meta["input_sha256"]
            or expected.posterior_sha256 != report["artifacts_sha256"]["posterior.npz"]
            or expected.earth_integrals_sha256 != report["artifacts_sha256"]["earth-integrals.json"]):
        raise ValueError(f"Changed survey or posterior in {slug}")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    laws = spatial_laws(data.xy, domain)
    support = laws[0].support
    checks = check_archive(regional, laws[0], domain, expected.components)
    station_km = domain.arc_km(domain.rho(data.xy))
    context = dict(slug=slug, input_sha256=expected.input_sha256, posterior_sha256=expected.posterior_sha256,
                   support=support, inner_disk_km=laws[0].inner_radius_km, rows=len(data.xy),
                   nearest_km=station_km.min(), **{f"within_{d:g}km": (station_km <= d).sum() for d in DISTANCES})
    still, local, finite_rows = [], [], []
    for scale in SCALES:
        for reach in REACHES:
            a, b = still_air(scale, reach, support)
            still.append(dict(slug=slug, scale_km=scale, reach_km=reach, support=support, log_median_km2=a,
                              log_mean_km2=b, mean_sign=int(np.sign(b))))
    original, checks["variance_error"] = None, 0.
    for j, law in enumerate((*laws, regional.continuation)):
        field = regional if j == len(laws) else None
        rows, contrasts, transport, variance_error = population(domain, law, field)
        checks["variance_error"] = max(checks["variance_error"], variance_error)
        key = dict(slug=slug, population=PRIOR if field is None else ARCHIVED, mode=law.mode)
        l, f = tables(key, rows, contrasts)
        local.extend(l)
        finite_rows.extend(f)
        if j == 0:
            original = rows, contrasts, transport
        elif j == 1:
            checks["normalization_class_error"] = discrepancy(rows, original[0])
            checks["normalization_probability_error"] = discrepancy(contrasts, original[1])
            checks["normalization_contrast_error"] = max(
                discrepancy(transport[s], original[2][s]) for s in SCALES)
    return dict(**context, **checks), still, local, finite_rows


def run(root, output):
    validate_prior()
    records = cases(root)
    identities = pd.read_csv(HISTORY, usecols=[
        "slug", "input_sha256", "posterior_sha256", "earth_integrals_sha256", "components"
    ]).drop_duplicates().set_index("slug")
    if len(records) != 29 or not identities.index.is_unique or set(records) != set(identities.index):
        raise ValueError("Expected the historical 29-survey archive")
    result = dict(context=[], still=[], local=[], contrasts=[])
    for slug in sorted(records):
        context, still, local, finite_rows = survey(records[slug], identities.loc[slug])
        result["context"].append(context)
        result["still"].extend(still)
        result["local"].extend(local)
        result["contrasts"].extend(finite_rows)
        print(slug, context["components"], context["variance_error"], context["normalization_probability_error"],
              flush=True)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in result.items():
        data = pd.DataFrame(rows).to_csv(index=False, float_format="%.15g").encode()
        if name == "contrasts":
            with (output/"contrasts.csv.gz").open("wb") as stream:
                with gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as z:
                    z.write(data)
        else:
            (output/(name+".csv")).write_bytes(data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    run(args.root, args.output)
