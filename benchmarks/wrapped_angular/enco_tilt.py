"""Conservative volume expectations with Gaussian event tilting and sector averages.

This is a development calculation on the 29-case archive. See the frozen
derivation in comparisons/wrapped-angular-covariance/enco-tilt/design.md.
"""

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.geometry import (
    NOISES, SCALES, SHAPES, Continuation, basis, local_kernel, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES
from .enco_censored import CANDIDATES, CASES, CONTROLS, RADII, event_box, shared_positions
from .enco_tail import archived, cases
from .sector_probability import ANGLE_INDEX, Sector, mean_basis, mean_transport_floor

HALF_ANGLES = (.5, 2., 5., 9., 15.)
CHECKS = Path(__file__).resolve().parents[2] / "comparisons/wrapped-angular-covariance/enco-censored"
LOG_SKIP = 32.


@dataclass
class Conditional:
    design: tuple
    loga: np.ndarray
    b: np.ndarray
    C: np.ndarray
    T: np.ndarray
    mu: np.ndarray
    H: np.ndarray
    lo: np.ndarray
    hi: np.ndarray


@dataclass
class Sectors:
    regions: tuple
    centres: np.ndarray
    errors: np.ndarray
    log_kernel: np.ndarray
    widths: int


def grouped(data, domain, continuation, *, scales=SCALES, noises=NOISES,
            geometries=GEOMETRIES, archives=ARCHIVES):
    """Condition only on the point readings, keeping the latent event block intact."""
    if np.any(data.lower_censored & ~data.interval):
        raise ValueError("The specified archive uses point fitting for lower-only reports")
    d = data.canonical()
    point = np.flatnonzero(~d.censored)
    bound = np.flatnonzero(d.censored)
    n = len(point)
    if n == 0:
        raise ValueError("No exact rows")
    d = d.subset(np.r_[point, bound])
    lo = np.where(d.interval[n:], d.log_value[n:], -np.inf)
    hi = np.where(d.interval[n:], d.interval_log_upper[n:], d.log_value[n:])
    axis = domain.axis_scale
    xy = d.xy*[1./axis, axis]
    local = {length: local_kernel(xy, xy, length) for f, length, _ in archives if f}
    for scale in scales:
        mean = transported_mean(d.xy, axis, scale, continuation)
        for amplitude, power in geometries:
            design = (scale, amplitude, power)
            B = basis(d.xy, axis, *design, "wrapped", continuation)
            gram = B @ B.T
            for noise, (f, length, prior) in product(noises, archives):
                K = gram + np.diag(d.log_sd**2 + (1.-f)*noise**2 + 1.e-9)
                if f:
                    K += f*noise**2*local[length]
                chol = np.linalg.cholesky(K)
                L, G, H = chol[:n, :n], chol[n:, :n], chol[n:, n:]
                residual = solve_triangular(L, (d.log_value[:n]-mean[:, :n]).T, lower=True).T
                loga = (continuation.log_shape_prior + np.log(prior)-np.log(np.diag(L)).sum()
                        - .5*np.sum(residual**2, axis=1))
                projected = solve_triangular(chol, B, lower=True)
                P, T = projected[:n], projected[n:]
                C = np.eye(B.shape[1]) - P.T @ P
                # Both C >= T' T and C <= I are required. The second follows
                # directly from construction, the first is checked without jitter.
                np.linalg.cholesky(C-T.T @ T)
                yield Conditional(design, loga, residual @ P, C, T, mean[:, n:]+residual @ G.T, H, lo, hi)


def make_sectors(design, continuation, domain, cells, radii=RADII, angles=HALF_ANGLES):
    """Keep radial bands disjoint. Angular alternatives for a band overlap."""
    edges = np.asarray(radii)
    if (edges.ndim != 1 or not np.all(np.diff(edges) > 0.) or len(edges) < 2
            or edges[-1] >= domain.rho_max or not len(angles) or angles[0] != .5):
        raise ValueError("Expected disjoint bands within the Earth disk and a fixed 0.5 degree control")
    regions = tuple(Sector(a, b, width) for a, b in zip(edges[:-1], edges[1:], strict=True)
                    if a >= continuation.inner_radius_km for width in angles)
    if not regions:
        raise ValueError("No admissible bands")
    values = [mean_basis(r, design, continuation.support, cells) for r in regions]
    centres, errors = (np.stack(parts) for parts in zip(*values, strict=True))
    log_kernel = np.array([np.log(r.area*1.e-5) + mean_transport_floor(
        r, design[0], cells, continuation.mode) for r in regions])
    if not (np.isfinite(centres).all() and np.isfinite(log_kernel).all() and (errors >= 0.).all()):
        raise ArithmeticError("Invalid geometry enclosure")
    return Sectors(regions, centres, errors, log_kernel, len(angles))


def tilted_box(mu, chol, lo, hi):
    """As in event_box, returning only the tilted Jensen term and whitened offset.

    The first two axes of mu identify the sector and shape. All entries share
    the same conditional event covariance and the same observation thresholds.
    """
    m = chol.shape[0]
    if not m:
        return np.zeros(mu.shape[:-1]), mu
    inverse = solve_triangular(chol, np.eye(m), lower=True)
    precision = np.sum(inverse**2, axis=0)
    tau = 1./np.sqrt(precision)
    distance = np.abs(mu-np.clip(mu, lo, hi))
    width = np.minimum(hi-lo, np.sqrt(12.)*tau/(1.+distance/tau))
    centre = np.clip(mu, lo+width*.5, hi-width*.5)
    width = np.minimum(width, 2.*np.minimum(centre-lo, hi-centre))
    if not ((centre-.5*width >= lo) & (centre+.5*width <= hi) & (width > 0.)).all():
        raise ArithmeticError("Tilted box collapsed or escaped the interval")
    z = (centre-mu) @ inverse.T
    logprob = np.sum(np.log(width/(np.sqrt(2.*np.pi)*np.diag(chol))), axis=-1)
    logprob -= .5*np.sum(z**2, axis=-1)+(width**2) @ precision/24.
    if not np.isfinite(logprob).all() or np.any(logprob > 1.e-10):
        raise ArithmeticError("Invalid tilted log probability floor")
    return logprob, z


def sector_terms(g, sectors, *, skip=True):
    """Return weighted sector log floors with two choices of basis allowance.

    The cheaper norm penalty is valid for every term. When skip=True we leave
    it in place for negligible terms. The total possible increase forgone
    is bounded for each group and band by exp(-LOG_SKIP) times the largest
    computed fixed-angle lower contribution within that group and band.
    """
    c, e = sectors.centres, sectors.errors
    axes = np.tile(ANGLE_INDEX, 3)
    if len(axes) != len(g.b) or g.design[0] <= 0.:
        raise ValueError("Incompatible all-bearing shape geometry")
    cc = c @ g.C
    variance = np.sum(cc*c, axis=-1)
    if not np.all(variance > 0.):
        raise ArithmeticError("Degenerate conditional variance")
    # Apply each bearing only to components having this transport direction.
    means = np.empty((len(c), len(axes)))
    for j in range(c.shape[1]):
        selected = np.flatnonzero(axes == j)
        means[:, selected] = np.ascontiguousarray(c[:, j]) @ g.b[selected].T
    shifted = g.mu + ((c @ g.T.T) @ g.H.T)[:, axes]
    J, z = tilted_box(shifted, g.H, g.lo, g.hi)
    base = sectors.log_kernel + g.loga + means + .5*variance[:, axes] + J
    maximum = np.linalg.norm(e, axis=-1)[:, axes]*(
        np.linalg.norm(g.b, axis=-1) + np.linalg.norm(c, axis=-1)[:, axes] + np.linalg.norm(z, axis=-1))
    norm = base-maximum
    allowance = maximum.copy()
    if skip:
        fixed = norm[::sectors.widths].max(axis=1)
        cut = np.repeat(fixed, sectors.widths)-LOG_SKIP-np.log(sectors.widths*len(g.b))
        selected = base >= cut[:, None]
    else:
        selected = np.ones_like(base, bool)
    r, i = np.nonzero(selected)
    for first in range(0, len(r), 1024):
        sl = slice(first, first+1024)
        k, j = r[sl], i[sl]
        label = axes[j]
        linear = g.b[j] + cc[k, label] + z[k, j] @ g.T
        allowance[k, j] = np.einsum("ij,ij->i", e[k, label], np.abs(linear))
    if not (np.isfinite(allowance).all() and np.all(allowance <= maximum + 1.e-10)):
        raise ArithmeticError("Coordinatewise penalty exceeds its norm bound")
    return base-allowance, norm, selected.sum()


def lower_bound(data, domain, mode, cells=256, *, radii=RADII, angles=HALF_ANGLES, skip=True, **settings):
    """Mix band contributions in log space, using the original untilted denominator."""
    continuation = Continuation.from_training(mode, data.xy, domain.axis_scale)
    key = None
    factors, bands = [], []
    peak = None
    terms, coordinate_terms = 0, 0
    for gid, g in enumerate(grouped(data, domain, continuation, **settings)):
        if key != g.design:
            sectors = make_sectors(g.design, continuation, domain, cells, radii, angles)
            key = g.design
        box = event_box(g.mu, g.H, g.lo, g.hi)
        factors.append(np.column_stack((g.loga, g.loga+box.log_floor, g.loga+box.log_ceiling)))
        adjusted, norm, count = sector_terms(g, sectors, skip=skip)
        terms += adjusted.size
        coordinate_terms += count
        fixed = adjusted[::sectors.widths]
        shape = (len(fixed), sectors.widths, len(g.b))
        values = np.stack((fixed, adjusted.reshape(shape).max(axis=1), norm.reshape(shape).max(axis=1)))
        bands.append(logsumexp(values, axis=2))
        r, i = np.unravel_index(adjusted.argmax(), adjusted.shape)
        if peak is None or adjusted[r, i] > peak["log_contribution"]:
            peak = dict(log_contribution=adjusted[r, i], group_id=gid, shape_id=i,
                        scale_km=g.design[0], **vars(sectors.regions[r]))
    factors = np.vstack(factors)
    point, event_lo, event_hi = logsumexp(factors, axis=0)
    if not np.isfinite([point, event_lo, event_hi]).all() or not event_lo <= event_hi+1.e-8 <= point+2.e-8:
        raise ArithmeticError("Invalid mixture event evidence")
    peak["log_contribution"] -= event_hi
    by_band = logsumexp(np.stack(bands), axis=0)-event_hi
    fixed, angular, norm = logsumexp(by_band, axis=1)
    if angular < max(norm, fixed)-1.e-10 or not np.isfinite(by_band).all():
        raise ArithmeticError("Angular envelope inconsistent with fixed control")
    totals = dict(components=len(factors), bands=by_band.shape[1], cells=cells,
                  log_event_floor=event_lo-point, log_event_ceiling=event_hi-point,
                  fixed_log_floor=fixed, best_log_floor=angular, norm_log_floor=norm,
                  fixed_floor_km3=np.exp(fixed), best_floor_km3=np.exp(angular),
                  norm_floor_km3=np.exp(norm), terms=terms, coordinate_terms=coordinate_terms,
                  **peak)
    rows = [dict(start=band.start, end=band.end, fixed_log_floor=f, best_log_floor=a, norm_log_floor=n)
            for band, (f, a, n) in zip(sectors.regions[::sectors.widths], by_band.T, strict=True)]
    return totals, rows


def calculate(record, checks, cells, mode):
    """Recheck the observation edition and the untilted denominator independently."""
    data, meta = audited_data(record["path"])
    field, domain, _, report, _ = archived(record["folder"])
    slug = record["slug"]
    if mode == "archived":
        mode = field.continuation.mode
    base, positions = checks
    control = base.loc[(slug, mode)]
    if (meta["input_sha256"] != report["input_sha256"] or meta["vent_lonlat"] != report["vent_lonlat"]
            or control.input_sha256 != meta["input_sha256"] or shared_positions(data) != positions[slug]):
        raise ValueError("Mismatched survey or coordinate identities")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    totals, rows = lower_bound(data, domain, mode, cells)
    if totals["components"] != control.components:
        raise ValueError("Changed discrete prior")
    np.testing.assert_allclose([totals["log_event_floor"], totals["log_event_ceiling"]],
                               [control.log_event_floor, control.log_event_ceiling], rtol=1.e-9, atol=1.e-9)
    if np.isfinite(control.ceiling_km3) and totals["best_floor_km3"] > control.ceiling_km3:
        raise ValueError("Lower and upper volume bounds cross")
    identity = dict(slug=slug, mode=mode, input_sha256=meta["input_sha256"])
    summary = dict(**identity, previous_floor_km3=control.bands_floor_km3, **totals)
    return summary, [dict(**identity, cells=cells, **row) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=CASES+CONTROLS, action="append")
    parser.add_argument("--mode", choices=("archived", *CANDIDATES), action="append")
    parser.add_argument("--checks", type=Path, default=CHECKS)
    args = parser.parse_args()
    records = cases(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    checks = (pd.read_csv(args.checks / "bounded-surveys.csv").set_index(["slug", "mode"]),
              json.loads((args.checks / "shared-positions.json").read_text()))
    for slug in args.case or CASES+CONTROLS:
        for mode in args.mode or ("archived", *CANDIDATES):
            summary, bands = [], []
            for cells in ((256, 512) if mode == "archived" else (256,)):
                result, rows = calculate(records[slug], checks, cells, mode)
                summary.append(result)
                bands.extend(rows)
                print(slug, mode, cells, result["previous_floor_km3"], result["fixed_floor_km3"],
                      result["best_floor_km3"], result["norm_floor_km3"], flush=True)
            for name, result in (("bounds", summary), ("bands", bands)):
                pd.DataFrame(result).to_csv(args.output / (slug+"-"+mode+"-"+name+".csv"),
                                            index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
