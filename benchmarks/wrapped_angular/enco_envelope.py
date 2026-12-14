"""Pointwise enclosures of the full-prior corrected expectations on Earth.

Use finite events and no observed upper-only rows. The input and proof are
specified in comparisons/wrapped-angular-covariance/enco-envelope/design.md.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.models.wrapped_angular.geometry import (
    BANDS, BEARING_INDEX, NORMALIZED_TRANSPORT, SHAPES, TAPERED_ADVECTION,
    Continuation, heat_weights, log_planar_amplification,
)
from .enco_censored import CANDIDATES, event_box
from .enco_tail import archived, cases
from .enco_tilt import grouped
from .gaussian_box import box_bounds

CASES = ("mocho-enco", "mocho-pirehueico")
DIAMETER = 2.*6371.007180918


@dataclass
class Mesh:
    edges: np.ndarray
    count: int
    low: np.ndarray
    high: np.ndarray
    theta: np.ndarray
    half: float
    area: np.ndarray


def mesh(domain, inner, level):
    """Nested partitions in equal-area radius and bearing, with no truncation."""
    if not 0. <= inner < domain.rho_max or level < 0 or not isinstance(level, int):
        raise ValueError("Expected the inner radius in the disk and a nonnegative integer level")
    edges = np.unique(np.r_[0., inner, 1.5*2.**np.arange(14), domain.rho_max])
    if edges[-1] != domain.rho_max:
        raise ValueError("This partition requires the full authalic disk")
    for _ in range(level):
        edges = np.sort(np.r_[edges, .5*(edges[1:]+edges[:-1])])
    if not (np.diff(edges) > 0.).all():
        raise ArithmeticError("A radial cell collapsed")
    count = 32*2**level
    half = np.pi/count
    theta = np.tile((np.arange(count)+.5)*2.*half, len(edges)-1)
    low, high = (np.repeat(x, count) for x in (edges[:-1], edges[1:]))
    area = half*(high-low)*(high+low)
    np.testing.assert_allclose(area.sum(), np.pi*domain.rho_max**2, rtol=1.e-13)
    return Mesh(edges, count, low, high, theta, half, area)


def rim(r):
    return np.sqrt(np.maximum(0., 1.-(r/DIAMETER)**2))


def max_cos(angle, half):
    """Maximum of cos(t) on the interval [angle-half,angle+half] modulo 2 pi."""
    distance = np.abs((angle+np.pi) % (2.*np.pi)-np.pi)
    return np.minimum(1., np.cos(np.maximum(0., distance-half))+1.e-14)


def radial_step(r, inner):
    """Exact monotone continuation including the unsampled core."""
    square = r[:, None]**2
    boundary = inner**2
    z = np.maximum(0., boundary-square)/(boundary+BANDS**2)
    inside = 1.-BANDS**2*(1.+z+z*z)/(boundary+BANDS**2)
    return np.where(square < boundary, inside, square/(square+BANDS**2))


def basis_ranges(grid, design, continuation):
    """Boxes for every point in the cells. The sine and cosine ranges may cross zero."""
    scale, amplitude, power = design
    if scale < BANDS[0] or amplitude <= 0. or power <= 0.:
        raise ValueError("Unsupported design")
    r0, r1 = grid.low, grid.high
    spectrum = heat_weights(float(power))
    h0 = r0/np.hypot(scale, r0)*rim(r1)
    h1 = r1/np.hypot(scale, r1)*rim(r0)

    def reference(h):
        return 1.+sum(h**(2*j)/j**(2*power) for j in (1, 2, 3))

    def variance(h):
        return sum(a*a*h**(2*j) for j, a in enumerate(spectrum))

    norm0 = np.sqrt(reference(h0)/variance(h1))
    norm1 = np.sqrt(reference(h1)/variance(h0))
    amplitude /= np.sqrt(3.)
    low, high = [np.full(len(r0), 4.)], [np.full(len(r0), 4.)]
    lower = amplitude*radial_step(r0, continuation.inner_radius_km)
    upper = amplitude*radial_step(r1, continuation.inner_radius_km)
    low.append(lower*(norm0*spectrum[0])[:, None])
    high.append(upper*(norm1*spectrum[0])[:, None])

    def angular(j, lo, hi):
        for phi in (0., np.pi/2):
            phase = j*grid.theta-phi
            minimum = -max_cos(phase-np.pi, j*grid.half)[:, None]
            maximum = max_cos(phase, j*grid.half)[:, None]
            low.append(minimum*np.where(minimum >= 0., lo, hi))
            high.append(maximum*np.where(maximum >= 0., hi, lo))

    lower = amplitude*radial_step(r0, 0.)
    upper = amplitude*radial_step(r1, 0.)
    for j, coefficient in enumerate(spectrum[1:], 1):
        angular(j, lower*(norm0*coefficient*h0**j)[:, None], upper*(norm1*coefficient*h1**j)[:, None])
    if continuation.support:
        g0 = r0/np.hypot(BANDS[0], r0)*rim(r1)
        g1 = r1/np.hypot(BANDS[0], r1)*rim(r0)
        for j in (1, 2, 3):
            length = BANDS[2] if j == 1 else BANDS[1]
            lo = np.maximum(0., g0**j-h1**j)*(length/np.hypot(r1, length))**j
            hi = np.maximum(0., g1**j-h0**j)*(length/np.hypot(r0, length))**j
            angular(j, lo[:, None]*continuation.support/j, hi[:, None]*continuation.support/j)
    left, right = np.column_stack(low), np.column_stack(high)
    if not (left <= right+1.e-12).all():
        raise ArithmeticError("Crossing basis bounds")
    return .5*(left+right), .5*(right-left)+2.e-12


def transport_ceiling(grid, scale, continuation):
    """Bound all three angular dilution rules using the actual posterior geometry."""
    if continuation.mode not in CANDIDATES:
        raise ValueError("Only corrected kernels are in scope")
    r0, r1 = grid.low[:, None], grid.high[:, None]
    q0, q1 = np.hypot(r0, scale), np.hypot(r1, scale)
    reach, e, bearing = np.asarray(SHAPES).T
    alpha = 1./(reach*(1.-e))
    c = max_cos(grid.theta[:, None]-bearing, grid.half)
    direction = c*np.where(c >= 0., rim(r0), rim(r1))
    projected = direction*np.where(c >= 0., r1/q1, r0/q0)
    base = np.log(100.)+np.log1p(alpha*q0)-np.log1p(alpha*scale)-3.*np.log(q0/scale)
    if continuation.mode == NORMALIZED_TRANSPORT:
        k = e*direction
        best = np.clip(scale*k/np.sqrt(1.-k*k), r0, r1)
        base -= alpha*(np.hypot(best, scale)-scale-k*best)+log_planar_amplification(scale, reach, e)
    elif continuation.mode == TAPERED_ADVECTION:
        base -= alpha*(q0-scale)*(1.-e*projected)
    deflection = np.maximum(0., 1.-projected)
    unresolved = np.asarray(continuation.upwind_variance)[BEARING_INDEX]
    rate = e/(1.-e)*(1.-scale/q0)
    base -= 3.*np.log1p(unresolved*rate*(scale/q1)*(.5*deflection)**3)
    finite = base-3.*np.log1p(rate*deflection*(scale/q1))
    long_range = base-3.*np.log1p(rate*deflection)
    return np.column_stack((base, finite, long_range))+1.e-9


@dataclass
class PosteriorBounds:
    beta: np.ndarray
    covariance: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    influence: np.ndarray
    slope: np.ndarray
    intercept: np.ndarray


def posterior_bounds(g):
    """Midpoint-conditioned coefficients and two bounds on the event tilt integral."""
    if not (np.isfinite(g.lo).all() and np.isfinite(g.hi).all()):
        raise ValueError("Finite intervals or an entirely point-valued survey are required")
    covariance = g.C - g.T.T @ g.T
    np.linalg.cholesky(covariance)
    if len(g.lo) == 0:
        zero, empty = np.zeros(len(g.b)), np.empty((len(g.b), 0))
        return PosteriorBounds(g.b, covariance, zero, zero, g.T, empty, zero)
    box = event_box(g.mu, g.H, g.lo, g.hi)
    tangent_lo, tangent_hi = box_bounds(g.lo, g.hi, g.mu[None], (g.H @ g.H.T)[None])
    lower = np.maximum(box.log_floor, tangent_lo[0])
    upper = np.minimum(box.log_ceiling, tangent_hi[0])
    if np.any(lower > upper+1.e-9):
        raise ArithmeticError("Incompatible event probability limits")
    half = .5*(g.hi-g.lo)
    z = solve_triangular(g.H, (g.lo+half-g.mu).T, lower=True).T
    beta = g.b + z @ g.T
    A = solve_triangular(g.H.T, g.T, lower=False)
    gradient = solve_triangular(g.H.T, -z.T, lower=False).T
    center_log_mass = (np.log(2.*half/(np.sqrt(2.*np.pi)*np.diag(g.H))).sum()
                       -.5*np.sum(z*z, axis=1))
    delta = np.abs(gradient)*half
    return PosteriorBounds(beta, covariance, lower, upper, A*half[:, None],
                           delta/3., center_log_mass + np.sum(delta**2, axis=1)/6.)


def log_ceiling(c, d, posterior):
    """Log upper bound on conditional E[exp(w beta) times the event indicator].

    Each cell allows any row w inside its pointwise basis box. The conditional
    expectation is with respect to all Gaussian coefficients and finite event
    logs after conditioning on the exact measurements.
    """
    p = posterior
    cov = c @ p.covariance
    quadratic = .5*np.sum(cov*c+d*d, axis=1)+np.sum(d*np.abs(cov), axis=1)
    result = c @ p.beta.T
    result += d @ np.abs(p.beta).T
    result += quadratic[:, None]
    if len(p.influence):
        v = np.abs(c @ p.influence.T) + d @ np.abs(p.influence).T
        first = p.upper + np.sum(v, axis=1)[:, None]
        second = v @ p.slope.T + p.intercept
        second += np.sum(v*v, axis=1)[:, None]/6.
        result += np.minimum(first, second)
    return result


def envelope(data, domain, mode, level=0, *, batch=384, **settings):
    """Report an upper integral by annulus and for the whole mixture before screening."""
    if batch < 1 or data.censored.sum() != data.interval.sum():
        raise ValueError("Require a positive block size and only point and interval observations")
    continuation = Continuation.from_training(mode, data.xy, domain.axis_scale)
    grid = mesh(domain, continuation.inner_radius_km, level)
    masses, groups = [], []
    last = None
    for g in grouped(data, domain, continuation, **settings):
        if last is None or last[0] != g.design[0]:
            kernel = transport_ceiling(grid, g.design[0], continuation)
        if last != g.design:
            c, d = basis_ranges(grid, g.design, continuation)
            last = g.design
        p = posterior_bounds(g)
        masses.append(np.column_stack((g.loga, g.loga+p.lower, g.loga+p.upper)))
        cells = np.empty(len(grid.low))
        for j in range(0, len(cells), batch):
            sl = slice(j, j+batch)
            bound = log_ceiling(c[sl], d[sl], p)
            bound += kernel[sl]
            bound += g.loga
            cells[sl] = logsumexp(bound, axis=1)
        if not np.isfinite(cells).all():
            raise ArithmeticError("Nonfinite sector moment")
        groups.append(cells)
    point, floor, ceiling = logsumexp(np.vstack(masses), axis=0)
    if not floor <= ceiling+1.e-9 <= point+2.e-9:
        raise ArithmeticError("Invalid total event probabilities")
    volume = logsumexp(np.stack(groups), axis=0) + np.log(1.e-5*grid.area) - floor
    totals = np.exp(logsumexp(volume.reshape(-1, grid.count), axis=1))
    if not np.isfinite(totals).all() or not (totals > 0.).all():
        raise ArithmeticError("Unrepresentable band volume upper bound")
    annuli = [dict(low_km=a, high_km=b, upper_km3=u)
              for a, b, u in zip(grid.edges[:-1], grid.edges[1:], totals, strict=True)]
    planet = 4.*np.pi/3.*domain.authalic_radius_km**3
    details = dict(mode=mode, level=level, components=sum(len(x) for x in masses), radial=len(totals),
                   bearings=grid.count, cells=len(grid.low), area_km2=grid.area.sum(),
                   inner_radius_km=continuation.inner_radius_km, log_event_floor=floor-point,
                   log_event_ceiling=ceiling-point, upper_km3=totals.sum(), threshold_km3=planet,
                   upper_planet_probability=min(1., totals.sum()/planet))
    return details, annuli


def calculate(record, mode, levels, checks):
    data, meta = audited_data(record["path"])
    _, domain, _, report, _ = archived(record["folder"])
    old = checks.loc[(record["slug"], mode)]
    if (meta["input_sha256"] != old.input_sha256 or meta["input_sha256"] != report["input_sha256"]
            or meta["vent_lonlat"] != report["vent_lonlat"]):
        raise ValueError("Mismatched original observations")
    np.testing.assert_array_equal(data.row_ids, report["fit"]["training_rows"])
    rows, bands = [], []
    identity = dict(slug=record["slug"], input_sha256=meta["input_sha256"])
    for level in sorted(levels):
        result, layers = envelope(data, domain, mode, level)
        if (old.components != result["components"] or result["log_event_floor"] < old.log_event_floor-1.e-8
                or result["log_event_ceiling"] > old.log_event_ceiling+1.e-8):
            raise ValueError("Changed prior or inconsistent denominator")
        if rows and result["upper_km3"] > rows[-1]["upper_km3"]*(1.+1.e-8):
            raise ArithmeticError("Investigate upper bound increase upon subdivision")
        print(record["slug"], mode, level, result["upper_km3"], result["upper_planet_probability"], flush=True)
        rows.append(dict(**identity, previous_ceiling_km3=old.ceiling_km3, **result))
        bands.extend(dict(**identity, mode=mode, level=level, **layer) for layer in layers)
    return rows, bands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--mode", choices=CANDIDATES, action="append")
    parser.add_argument("--level", type=int, choices=(0, 1, 2), action="append")
    args = parser.parse_args()
    records = cases(args.root)
    source = Path(__file__).resolve().parents[2] / "comparisons/wrapped-angular-covariance/enco-censored"
    checks = pd.read_csv(source / "bounded-surveys.csv").set_index(["slug", "mode"])
    args.output.mkdir(parents=True, exist_ok=True)
    bounds, annuli = [], []
    for slug in args.case or CASES:
        for mode in args.mode or CANDIDATES:
            result, layers = calculate(records[slug], mode, args.level or (0, 1), checks)
            bounds.extend(result)
            annuli.extend(layers)
            for filename, values in (("ceilings.csv", bounds), ("annuli.csv", annuli)):
                pd.DataFrame(values).to_csv(args.output / filename, index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
