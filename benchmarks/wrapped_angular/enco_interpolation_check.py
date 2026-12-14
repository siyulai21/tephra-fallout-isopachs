"""Controls for interpolation, convexity, mass allocation and disk quadrature."""

import argparse
from itertools import product
from math import factorial
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, logsumexp, ndtri, roots_legendre

from src.empirical_isopach.core.earth import EarthDomain, earth_cells
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular import geometry as geo
from .enco_censored import CANDIDATES
from .enco_envelope import Mesh, PosteriorBounds, mesh, posterior_bounds, transport_ceiling
from .enco_interpolation import PASSES, TOL, corners, refinement, vertex_subset, vertices, weights
from .enco_moments import ORDERS, log_norms, thresholds
from .enco_oracle import CORE, LABEL, REACH, control, isotropic_volume
from .enco_rearrangement import STEPS, cell_distribution, crossing
from .enco_screen import condition_all


PROB = (.001, .025, .5, .99, 1.)
DOMAIN = EarthDomain.wgs84(-39.)


def leq(a, b, message):
    gap = np.asarray(a)-np.asarray(b)
    d = float(np.max(gap))
    if not np.isfinite(gap).all() or d > TOL:
        raise ArithmeticError(f"{message}: violation {d!r}")
    return d


def no_event(beta, covariance):
    b = np.asarray(beta)
    zeros = np.zeros(len(b))
    empty = np.empty((0, b.shape[1]))
    return PosteriorBounds(b, np.asarray(covariance), zeros, zeros, empty, empty.T, zeros)


def functional(base, w, d, posterior):
    """Enclose both function families at each possibly perturbed vertex."""
    norms = log_norms(base, w, d, posterior)
    m, s = cell_distribution(base, w, d, posterior)
    tail = np.array([logsumexp(m+log_ndtr(s[:, None]+ndtri(p)), axis=0) for p in PROB])
    return np.vstack((norms, tail))


def synthetic():
    """A single parent cell with a bilinear and a known nonlinear basis.

    The log transport decreases in both coordinates. Its exact upper on each
    fine cell is attained at the lower corner. Use independent product rules
    with positive weights for all direct integral comparisons.
    """
    a, b, n, step = 1., 4., 7, 4
    sub, lam = refinement(a, b, n, step)
    width = 2.*np.pi/n
    parts = np.arange(len(sub.area)).reshape(step, n, step)[:, 0, :].ravel()
    log_mass = (-.1*sub.low-.3*(sub.theta-sub.half)+np.log(sub.area*1.e-5))[parts]
    vertex = np.log(lam@np.exp(log_mass))[:, None]
    first = np.array([[.1, .4, 1.], [1., .1, 1.], [-.2, -.7, 1.], [.8, .2, 1.]])
    direction = np.array([.41, -.57, .13])
    mu = np.array([-.8, .6, .2])
    cov = {"deterministic": np.zeros((3, 3)), "singular": np.outer(direction, direction),
           "positive": np.diag([.3, .2, .1])+.3*np.outer(direction, direction)}
    labels = [("order", p) for p in ORDERS]+[("probability", q) for q in PROB]
    for order in (12, 24):
        roots, coeff = roots_legendre(order)
        x, y = (a.ravel() for a in np.meshgrid(.5*(roots+1.), .5*(roots+1.)))
        r, theta = a+(b-a)*x, width*y
        area = .25*np.outer(coeff, coeff).ravel()*(b-a)*width*r
        np.testing.assert_allclose(area.sum(), .5*width*(b-a)*(a+b), atol=1.e-13, rtol=0.)
        bilinear = np.array([(1.-x)*(1.-y), (1.-x)*y, x*(1.-y), x*y]).T
        np.testing.assert_allclose(bilinear.sum(axis=1), 1., atol=1.e-15, rtol=0.)
        for disturbed, (name, matrix) in product((0, 1), cov.items()):
            amplitude = disturbed*np.array([.12, -.17, .09])
            perturbation = 16.*x*(1.-x)*y*(1.-y)
            basis = bilinear@first+perturbation[:, None]*amplitude
            m = -.1*r-.3*theta+basis@mu+np.log(area*1.e-5)
            v = np.sum((basis@matrix)*basis, axis=1)
            if name == "singular":
                np.testing.assert_allclose(v, (basis@direction)**2, atol=1.e-14)
                v = (basis@direction)**2
            direct = np.r_[[logsumexp(m+.5*p*v) for p in ORDERS],
                           [logsumexp(m+.5*v+log_ndtr(np.sqrt(v)+ndtri(q))) for q in PROB]]
            center = first+.5*amplitude
            allowance = np.broadcast_to(.5*np.abs(amplitude), center.shape)
            upper = functional(vertex, center, allowance, no_event([mu], matrix)).ravel()
            leq(direct, upper, "Synthetic integral")
            for (kind, value), d, u in zip(labels, direct, upper, strict=True):
                yield dict(order=order, perturbed=disturbed, covariance=name, functional=kind, parameter=value,
                           log_direct=d, log_upper=u)


def interior(grid):
    """Five points in each cell, plus every sine or cosine extremum in its interior."""
    n = grid.count
    j = np.arange(len(grid.area))
    samples = [(j//n, j % n, np.full(len(j), u), np.full(len(j), v))
               for u, v in ((0., 0.), (1., 1.), (.5, .5), (.17, .89), (.81, .43))]
    for k in range(1, 9):
        x = np.arange(4*k)*n/(4*k)
        x = x[x != np.floor(x)]
        a, b = np.meshgrid(np.arange(len(grid.edges)-1), x)
        samples.append((a.ravel(), np.floor(b).astype(int).ravel(), np.full(b.size, .37), (b % 1.).ravel()))
    return tuple(np.concatenate(parts) for parts in zip(*samples, strict=True))


def direct_basis(grid, design, law, boxes, locations):
    """The same signed interpolation error must be covered at every incident vertex."""
    c, d, w = boxes
    n = grid.count
    i, j, u, v = locations
    r = grid.edges[i]*(1.-u)+grid.edges[i+1]*u
    theta = (j+v)*2.*grid.half
    xy = np.column_stack((r*np.sin(theta), r*np.cos(theta)))
    true = geo.basis(xy, 1., *design, "wrapped", law)
    indices = np.stack([i*n+j, i*n+(j+1) % n, (i+1)*n+j, (i+1)*n+(j+1) % n])
    coefficients = np.stack([(1.-u)*(1.-v), (1.-u)*v, u*(1.-v), u*v])
    error = true-sum(row[:, None]*w[idx] for idx, row in zip(indices, coefficients, strict=True))
    residual = max(leq(np.abs(error+w[idx]-c[idx]), d[idx], "Vertex basis") for idx in indices)
    return len(r), np.max(np.abs(error)), residual


def geometry():
    for level in (0, 1):
        grid = mesh(DOMAIN, 6.1, level)
        locations = interior(grid)
        for u, s, p in product((0., 1.), geo.SCALES, (1., 2.)):
            law = geo.Continuation(CANDIDATES[0], 6.1, (.5,)*16, u)
            design = s, 2., p
            coarse = vertices(grid, design, law, PASSES[0][1])
            fine = vertices(grid, design, law, PASSES[1][1])
            nested = vertex_subset(coarse, fine)
            for (_, divisions), box in zip(PASSES, (coarse, fine), strict=True):
                count, maximum, excess = direct_basis(grid, design, law, box, locations)
                yield dict(level=level, cells=len(grid.area), support=u, scale_km=s, power=p,
                           radial_divisions=divisions, points=count, maximum_error=maximum,
                           signed_error_excess=excess, nesting_excess=nested)


def transport():
    """Probe all 882 shape and dilution branches on individual subcells."""
    grid = mesh(DOMAIN, 6.1, 1)
    # Every radial strip, 16 angular sectors including the seam and poles.
    picks = np.arange(len(grid.area)).reshape(-1, grid.count)[:, 3::4].ravel()
    for (steps, _), mode, scale in product(PASSES, CANDIDATES, geo.SCALES):
        law = geo.Continuation(mode, 6.1, tuple(np.linspace(0., 1., 16)), 1.)
        maximum = -np.inf
        for u, v in ((0., 0.), (1., 1.), (.37, .76)):
            t = grid.theta[picks]+grid.half*(2.*v-1.)
            a, b = grid.low[picks], grid.high[picks]
            r = a+u*(b-a)
            low = a+np.clip(np.floor(u*steps), 0., steps-1.)*(b-a)/steps
            high = low+(b-a)/steps
            angle = grid.theta[picks]+grid.half*((2.*min(int(v*steps), steps-1)+1.)/steps-1.)
            sub = Mesh(grid.edges, grid.count*steps, low, high, angle, grid.half/steps, np.zeros_like(r))
            upper = transport_ceiling(sub, scale, law)
            xy = np.column_stack((r*np.sin(t), r*np.cos(t)))
            actual = geo.transported_mean(xy, 1., scale, law)
            maximum = max(maximum, leq(actual.T, upper, "Transport ceiling"))
        yield dict(mode=mode, level=1, steps=steps, scale_km=scale, shapes=len(actual),
                   points=3*len(picks), maximum_log_excess=maximum)


def isotropic_grid(grid, steps, law):
    """Shared lognormal multiplier. Check the production transport in every annulus."""
    fine, rows, pending = [], [], None
    for a, b in zip(grid.edges[:-1], grid.edges[1:], strict=True):
        sub, lam = refinement(a, b, grid.count, steps)
        # Isotropy implies constant value along each ring. Retain one sector
        # per radial subinterval for a direct check of every transport cap.
        pick = np.arange(0, len(sub.area), sub.count)
        little = Mesh(sub.edges, sub.count, sub.low[pick], sub.high[pick], sub.theta[pick], sub.half, sub.area[pick])
        q = np.hypot(sub.low, CORE)
        exact = (np.log(100.)+np.log1p(q/REACH)-np.log1p(CORE/REACH)-3.*np.log(q/CORE)
                 -(q-CORE)/REACH+1.e-9)
        np.testing.assert_allclose(exact[pick], transport_ceiling(little, CORE, law)[:, LABEL], rtol=0., atol=TOL)
        logs = exact+np.log(sub.area*1.e-5)
        fine.append(logs)
        bottom, top = corners(logs[:, None], grid.count, steps, lam)
        rows.append(bottom if pending is None else np.logaddexp(bottom, pending))
        pending = top
    return np.vstack([*rows, pending]), np.concatenate(fine)


def isotropic():
    """The exact total is 100 exp(Z). All cell scores share the same standard deviation."""
    t = np.sort(np.r_[20., 300., thresholds(DOMAIN)])
    true = log_ndtr(np.log(100.)-np.log(t))
    analytic = isotropic_volume(DOMAIN.rho_max)
    posterior = posterior_bounds(control(DOMAIN.rho_max, False))
    for mode, level, (steps, _) in product(CANDIDATES, (0, 1), PASSES):
        law = geo.Continuation(mode, 0., (0.,)*16)
        grid = mesh(DOMAIN, 0., level)
        base, fine = isotropic_grid(grid, steps, law)
        center, allowance = np.ones_like(base), np.zeros_like(base)
        logs = log_norms(base, center, allowance, posterior).ravel()
        truth = np.log(100.)+.5*np.asarray(ORDERS)
        direct = logsumexp(fine)-np.log(analytic)+truth
        leq(truth, logs, "Isotropic moments")
        np.testing.assert_allclose(logs, direct, rtol=0., atol=TOL)
        moments, sigma = cell_distribution(base, center, allowance, posterior)
        by_vertex = crossing(moments, sigma, t)
        # Exact reduction before scoring. All fine cells share the same
        # multiplier, so summing their positive weights commutes with scoring.
        by_fine_sum = crossing(direct[:1, None], np.ones(1), t)
        np.testing.assert_allclose(by_vertex.tangent, by_fine_sum.tangent, rtol=0., atol=TOL)
        np.testing.assert_allclose(by_vertex.secant, by_fine_sum.secant, rtol=0., atol=TOL)
        leq(true, by_vertex.tangent, "Isotropic survival")
        for k, step in enumerate(STEPS):
            for j, value in enumerate(t):
                yield dict(mode=mode, level=level, steps=steps, cells=len(grid.area), vertices=len(base),
                           fine_cells=len(fine), score_spacing=step, threshold_km3=value,
                           maximum_moment_error=np.max(np.abs(logs-direct)),
                           minimum_log_slack=np.min(logs-truth), truth_log_probability=true[j],
                           log_tangent=by_vertex.tangent[k, 0, j], log_direct=by_fine_sum.tangent[k, 0, j])


def partitions(split):
    """The original four annuli, optionally halved in the quadrature coordinate."""
    edges = np.array([0., 3., 30., 300., DOMAIN.rho_max])
    if not split:
        return edges
    x = np.log1p(edges/8.)
    return np.sort(np.r_[edges, 8.*np.expm1(.5*(x[1:]+x[:-1]))])


def areas():
    """Bound the positive Gauss–Legendre integration error for geometric area only.

    With t = log(1 + r/d), the full angular Jacobian is
    2π d² (exp(2t) − exp(t)). All its positive-order derivatives are
    positive and increasing for t >= 0. The endpoints therefore bracket
    the unknown derivative value in the classical Gauss remainder.
    """
    for n, bearings, split in ((6, 16, False), (10, 32, False), (6, 16, True)):
        edges = partitions(split)
        cells = earth_cells(DOMAIN, edges, n, bearings, 8.)
        for i, (a, b, (_, area)) in enumerate(zip(edges[:-1], edges[1:], cells, strict=True)):
            u = np.log1p(np.array([a, b])/8.)
            factor = (u[1]-u[0])**(2*n+1)*factorial(n)**4/((2*n+1)*factorial(2*n)**3)
            lo, hi = factor*(2.*np.pi*64.)*(2.**(2*n)*np.exp(2.*u)-np.exp(u))
            exact = np.pi*(b-a)*(b+a)
            error = exact-area.sum()
            if error < lo-1.e-13*exact or error > hi+1.e-13*exact or not np.all(area > 0.):
                raise ArithmeticError("Invalid Jacobian remainder for numerical quadrature")
            yield dict(radial_order=n, bearings=bearings, split=split, annulus=i, low_km=a, high_km=b,
                       area_exact_km2=exact, area_rule_km2=area.sum(), error_km2=error,
                       remainder_lower_km2=lo, remainder_upper_km2=hi)


def quadrature(group, law, order, bearings, *, split=False):
    """Positive quadrature on a different spatial grid of actual log means and variances."""
    blocks, variance, weights = [], [], []
    for xy, area in earth_cells(DOMAIN, partitions(split), order, bearings, 8.):
        axis = DOMAIN.axis_scale
        if not np.all(area > 0.) or np.any(DOMAIN.rho(xy) > DOMAIN.rho_max):
            raise ArithmeticError("Invalid positive quadrature")
        design = geo.basis(xy, axis, *group.design, "wrapped", law)
        transport = geo.transported_mean(xy, axis, group.design[0], law)
        v = np.sum((design@group.covariance)*design, axis=1)
        blocks.append(transport.T+design@group.beta.T+np.log(area*1.e-5)[:, None])
        variance.append(v)
        weights.append(area)
    area = np.concatenate(weights).sum()
    tolerance = 5.e-6 if not split and order == 6 else TOL
    np.testing.assert_allclose(area, np.pi*DOMAIN.rho_max**2, rtol=tolerance, atol=0.)
    m = np.vstack(blocks)
    v = np.concatenate(variance)
    norms = np.stack([logsumexp(m+.5*p*v[:, None], axis=0) for p in ORDERS])
    return norms, area


def reduced(*, split=False):
    """Every one of the 882 shapes on a smaller, fully conditioned prior."""
    data = Observations(
        xy=[[2., 1.], [2., 1.], [7., 4.], [-8., 9.]], log_value=[.3, -.15, .7, -.6],
        log_sd=[.12, .1, .05, 0.], row_ids=np.arange(4), censored=[False]*4,
        lower_censored=[False]*4, reported_minimum=[False, False, True, False])
    parameters = dict(scales=(48.,), noises=(.55,), geometries=((1., 1.),), archives=((.5, 30., 1.),))
    np.testing.assert_allclose(DOMAIN.rho_max, 2.*6371.007180918, rtol=0., atol=TOL)
    for mode in CANDIDATES:
        full, logw = condition_all(data, DOMAIN, mode, **parameters)
        if len(logw) != 882 or len(full.groups) != 1:
            raise ValueError("Unexpected reduced prior")
        group = full.groups[0]
        posterior = no_event(group.beta, group.covariance)
        law = full.continuation
        grid = mesh(DOMAIN, law.inner_radius_km, 0)
        rules = ((6, 16),) if split else ((6, 16), (10, 32))
        controls = {(n, m): quadrature(group, law, n, m, split=split) for n, m in rules}
        prior = None
        for subdivisions, strips in PASSES:
            vertex, direct, err, excess = weights(grid, group.design[0], law, subdivisions,
                                                  check_nested=prior is not None)
            box = vertices(grid, group.design, law, strips)
            c, d, _ = box
            limit = log_norms(vertex, c, d, posterior)
            if prior is not None:
                leq(direct, prior[0], "Fine transport upper integral")
                leq(vertex, prior[1], "Fine vertex transport upper integral")
                vertex_subset(prior[2], box)
            prior = direct, vertex, box
            for (n, m), (norms, area) in controls.items():
                # Compare full mixture integrals of the p-th powers of the
                # component norms. Retain componentwise quadrature overshoots
                # separately, as these coarse point rules are not enclosures.
                orders = np.asarray(ORDERS)[:, None]
                lhs = logsumexp(orders*norms+logw, axis=1)
                rhs = logsumexp(orders*limit+logw, axis=1)
                leq(lhs, rhs, "Reduced prior on the complete disk")
                for j, p in enumerate(ORDERS):
                    yield dict(mode=mode, steps=subdivisions, strips=strips, cells=len(grid.area),
                               vertices=len(c), components=len(logw), radial_order=n, bearings=m,
                               area_km2=area, order=p, quadrature_log_moment=lhs[j], upper_log_moment=rhs[j],
                               component_overshoots=int(np.sum(norms[j] > limit[j]+TOL)),
                               largest_log_norm_difference=np.max(norms[j]-limit[j]),
                               weight_error=err, nesting_excess=excess)


CONTROLS = dict(synthetic=synthetic, geometry=geometry, transport=transport, isotropic=isotropic, reduced=reduced,
                areas=areas, split=lambda: reduced(split=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--part", choices=tuple(CONTROLS), action="append")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.part or CONTROLS:
        start = process_time()
        frame = pd.DataFrame(CONTROLS[name]())
        frame.to_csv(args.output/(name+".csv"), index=False, float_format="%.15g")
        print(name, len(frame), "rows CPU s", process_time()-start, flush=True)
