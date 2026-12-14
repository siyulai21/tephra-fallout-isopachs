"""Numerical supplement for very small Gaussian probabilities on fixed vent contrasts.

A direct call to ndtr can give zero for a positive probability. Re-evaluate
every previously reported row with any ray smaller than 1e-250. Reconstruct
the variance through a Cholesky factor and retain natural logs throughout.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, logsumexp

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular import geometry as geo
from .enco_radial_study import HISTORY, spatial_laws
from .enco_tail import archived, cases
from .enco_vent import DISTANCES, RAYS, TOL, contrast_points, discrepancy
from .enco_vent_study import ARCHIVED, PRIOR, RAY_COLS, STATS, check_archive, coefficient_groups


CUTOFF = 1.e-250
KEYS = ["slug", "population", "mode", "inner_km", "outer_km", "factor"]


def tails(z):
    """Check log survival against both elementary Mills bounds for large arguments."""
    lp = log_ndtr(z)
    if not np.isfinite(lp).all() or np.any(lp > 0.):
        raise ArithmeticError("Unresolved Gaussian log tail")
    substantial = z < -10.
    if substantial.any():
        x = -z[substantial]
        y = lp[substantial]
        upper = -.5*(x*x+np.log(2.*np.pi))-np.log(x)
        lower = upper-np.log1p(1./(x*x))
        rounding = 1.e-10+1.e-14*np.abs(upper)
        if (y > upper+rounding).any() or (y < lower-rounding).any():
            raise ArithmeticError("Log normal probability escaped Mills bounds")
    return lp


def aggregate(logp, logw):
    """Integrate marginal, maximum and clipped-sum probabilities in log space."""
    mass = logw[:, None, None]
    lower = np.max(logp, axis=-1)
    upper = np.minimum(0., logsumexp(logp, axis=-1))
    table = np.concatenate((logp, lower[..., None], upper[..., None]), axis=-1)
    return logsumexp(table+mass, axis=0)


def radii(table):
    lo = np.searchsorted(DISTANCES, table.inner_km)
    hi = np.searchsorted(DISTANCES, table.outer_km)
    np.testing.assert_array_equal(DISTANCES[lo], table.inner_km)
    np.testing.assert_array_equal(DISTANCES[hi], table.outer_km)
    ray = np.arange(len(RAYS))
    return (i[:, None]*len(RAYS)+ray for i in (lo, hi))


def small_rows(table, domain, law, regional):
    i, j = radii(table)
    xy = contrast_points(domain)
    axis = domain.axis_scale if regional is None else regional.axis
    cache, terms = {}, {}
    out = np.full((len(table), len(RAYS)+2), -np.inf)
    for design, shapes, w, b, c in coefficient_groups(law, regional):
        # The normalized and original contrasts are identical analytically.
        # Use the original expression to avoid subtracting the large offset.
        if design[0] not in terms:
            unshifted = geo.LOCAL_DIRECTION if law.support else geo.CROSSWIND_POLAR
            comparison = (geo.Continuation(unshifted, law.inner_radius_km, law.upwind_variance, law.support)
                          if law.mode == geo.NORMALIZED_TRANSPORT else law)
            m = geo.transported_mean(xy, axis, design[0], comparison)
            terms[design[0]] = m[:, j]-m[:, i]-np.log(table.factor.to_numpy())[None, :, None]
        if design not in cache:
            u = geo.basis(xy, axis, *design, "wrapped", law)
            cache[design] = (u[j]-u[i]).reshape(len(table)*len(RAYS), -1)
        keep = w > 0.
        if not keep.any():
            continue
        dw = cache[design]
        mean = terms[design[0]][shapes[keep]]
        if b is not None:
            mean += (b[keep]@dw.T).reshape(mean.shape)
            dw = dw@np.linalg.cholesky(c)
        sd = np.linalg.norm(dw, axis=1).reshape(len(table), len(RAYS))
        if not np.all(sd > 0.):
            raise ArithmeticError("A finite contrast became deterministic")
        lp = tails(mean/sd)
        out = np.logaddexp(out, aggregate(lp, np.log(w[keep])))
    if not np.isfinite(out).all():
        raise ArithmeticError("Incomplete probability table")
    average = logsumexp(out[:, :-2], axis=1)-np.log(len(RAYS))
    result = np.column_stack((out[:, :-2], average, out[:, -2:]))
    old = table[STATS].to_numpy()
    discrepancy(np.exp(result), old)
    ok = old >= CUTOFF
    if ok.any():
        discrepancy(result[ok], np.log(old[ok]), TOL)
    if (np.any(result[:, -3] > result[:, -2]+TOL) or np.any(result[:, -2] > result[:, -1]+TOL)):
        raise ArithmeticError("Bad log-weighted union or ray probabilities")
    frame = table[KEYS].copy()
    frame[["log_"+x for x in STATS]] = result
    return frame


def replay(root, output):
    table = pd.read_csv(output/"contrasts.csv.gz")
    historical = pd.read_csv(HISTORY).drop_duplicates("slug").set_index("slug")
    records = cases(root)
    if set(records) != set(historical.index) or set(table.slug) != set(records) or len(table) != 29*4*30:
        raise ValueError("Incomplete historical input")
    wanted = table[table[RAY_COLS].min(axis=1) < CUTOFF]
    parts = []
    for slug, selected in wanted.groupby("slug", sort=False):
        field, domain, _, report, _ = archived(records[slug]["folder"])
        data, meta = audited_data(records[slug]["path"])
        row = historical.loc[slug]
        if (meta["input_sha256"] != row.input_sha256 or report["input_sha256"] != row.input_sha256
                or meta["vent_lonlat"] != report["vent_lonlat"]
                or report["artifacts_sha256"]["posterior.npz"] != row.posterior_sha256):
            raise ValueError("Different survey or regional packet")
        np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
        laws = spatial_laws(data.xy, domain)
        check_archive(field, laws[0], domain, row.components)
        lookup = {(PRIOR, w.mode): (w, None) for w in laws}
        lookup[ARCHIVED, field.continuation.mode] = field.continuation, field
        for key, subset in selected.groupby(["population", "mode"], sort=False):
            parts.append(small_rows(subset, domain, *lookup[key]))
    result = pd.concat(parts).sort_index()
    pd.testing.assert_frame_equal(wanted[KEYS], result[KEYS])
    print(len(result), "log-replayed rows, minimum log probability", result["log_any_lower"].min())
    result.to_csv(output/"small-log.csv", index=False, float_format="%.15g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay(args.root, args.output)
