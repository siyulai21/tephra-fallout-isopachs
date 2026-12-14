"""Upper integrals of a Gaussian regional field via convexity at perturbed vertices.

See comparisons/wrapped-angular-covariance/enco-interpolation/design.md.
"""

import numpy as np
from scipy.special import logsumexp

from src.empirical_isopach.models.wrapped_angular.geometry import BANDS, REFERENCE_ORDERS, basis, heat_weights
from .enco_envelope import Mesh, basis_ranges, max_cos, transport_ceiling


PASSES = ((4, 64), (8, 128))
TOL = 1.e-8


def layout(continuation, power):
    """For each coordinate store its cosine amplitude index, frequency and phase."""
    indices = list(range(1+len(BANDS)))
    orders, phase = [0]*len(indices), [0.]*len(indices)

    def add(k, count):
        cols = np.arange(len(indices), len(indices)+count, dtype=int)
        indices.extend(cols)
        indices.extend(cols)
        orders.extend([k]*(2*count))
        phase.extend([0.]*count + [np.pi/2.]*count)

    for k in range(1, len(heat_weights(float(power)))):
        add(k, len(BANDS))
    if continuation.support:
        for k in REFERENCE_ORDERS:
            add(k, 1)
    return np.asarray(indices), np.asarray(orders), np.asarray(phase)


def fraction_steps(count):
    if not isinstance(count, int) or count < 1:
        raise ValueError("Positive integer subdivisions required")
    return np.arange(count+1)/count


def radial_errors(edges, design, continuation, steps):
    """Enclose the error from radial interpolation on finer one-dimensional strips."""
    pick, order, phase = layout(continuation, design[-1])
    # At angle zero each cosine column gives the corresponding radial amplitude.
    endpoints = np.column_stack((np.zeros(len(edges)), edges))
    exact = basis(endpoints, 1., *design, "wrapped", continuation)
    if exact.shape[1] != len(pick):
        raise ValueError("Unexpected basis layout")
    value = exact[:, pick]
    if (value < -1.e-13).any():
        raise ArithmeticError("Nonnegative radial amplitudes required")
    coords = fraction_steps(steps)
    line = value[:-1, None, :]*(1.-coords[None, :, None])+value[1:, None, :]*coords[None, :, None]
    lo, hi = (value[:-1], value[1:])
    knots = np.linspace(edges[:-1], edges[1:], steps+1, axis=1)
    left, right = (knots[:, :-1].ravel(), knots[:, 1:].ravel())
    sections = Mesh(np.r_[left, edges[-1]], 1, left, right, np.zeros_like(left), 0.,
                    np.pi*(right-left)*(right+left))
    c, d = basis_ranges(sections, design, continuation)
    shape = (len(edges)-1, steps, len(pick))
    floor, ceiling = ((c+sign*d)[:, pick].reshape(shape) for sign in (-1., 1.))
    # The linear interpolation reaches its extrema at subinterval endpoints.
    small = np.min(floor-np.maximum(line[:, :-1], line[:, 1:]), axis=1)
    large = np.max(ceiling-np.minimum(line[:, :-1], line[:, 1:]), axis=1)
    if (small > large).any():
        raise ArithmeticError("Invalid signed radial error")
    # At scale 3 the local contrast is identically zero.
    if design[0] == BANDS[0] and continuation.support:
        small[:, -2*len(REFERENCE_ORDERS):] = 0.
        large[:, -2*len(REFERENCE_ORDERS):] = 0.
    return value, order, phase, small, large, np.maximum(lo, hi)


def incident(cells, operation):
    """Union of the signed error endpoints over all incident sectors including the angular seam."""
    horizontal = operation(cells, np.roll(cells, 1, axis=1))
    return np.concatenate((horizontal[:1], operation(horizontal[:-1], horizontal[1:]), horizontal[-1:]))


def vertices(grid, design, continuation, steps):
    """Vertex centres and nonnegative allowances reused across all shapes in a covariance group."""
    f, k, phase, low, high, peak = radial_errors(grid.edges, design, continuation, steps)
    theta = 2.*grid.half*np.arange(grid.count)
    g = np.cos(theta[:, None]*k-phase)
    centers = f[:, None, :]*g[None, :, :]
    mid = (theta[:, None]+grid.half)*k-phase
    minimum = -max_cos(mid-np.pi, grid.half*k)
    maximum = max_cos(mid, grid.half*k)
    products = [a[:, None, :]*b[None, :, :] for a in (low, high) for b in (minimum, maximum)]
    # A signed interpolation error follows from g''=-k²g in each angular interval.
    scale = .5*(grid.half*k)**2
    negative = np.minimum.reduce(products) + peak[:, None, :]*(scale*np.minimum(minimum, 0.))[None]
    positive = np.maximum.reduce(products) + peak[:, None, :]*(scale*np.maximum(maximum, 0.))[None]
    a, b = incident(negative, np.minimum), incident(positive, np.maximum)
    if np.any(b < a):
        raise ArithmeticError("Signed vertex error interval crossed")
    shift = .5*(a+b)
    allowance = .5*(b-a)+2.e-11
    # The intercept is exactly constant over the disk.
    shift[:, :, 0] = 0.
    allowance[:, :, 0] = 0.
    shape = (-1, f.shape[1])
    return (centers+shift).reshape(shape), allowance.reshape(shape), centers.reshape(shape)


def refinement(a, b, bearings, steps):
    """All refined cells in one coarse annulus, with four exact mean interpolation coefficients."""
    if not 0. <= a < b or bearings < 1:
        raise ValueError("Invalid annulus")
    units = fraction_steps(steps)
    edges = np.linspace(a, b, steps+1)
    if (np.diff(edges) <= 0.).any():
        raise ArithmeticError("Collapsed radial strip")
    count = bearings*steps
    left, right = np.repeat(edges[:-1], count), np.repeat(edges[1:], count)
    theta = np.tile((np.arange(count)+.5)*(2.*np.pi/count), steps)
    area = np.pi/count*(right-left)*(right+left)
    sub = Mesh(edges, count, left, right, theta, np.pi/count, area)
    x, y = edges[:-1], edges[1:]
    mean = x + (y-x)*(x+2.*y)/(3.*(x+y))
    u, v = (mean-a)[:, None]/(b-a), (.5*(units[:-1]+units[1:]))[None, :]
    lam = np.stack(((1.-u)*(1.-v), (1.-u)*v, u*(1.-v), u*v)).reshape(4, -1)
    if (lam <= 0.).any():
        raise ArithmeticError("Nonpositive interpolation weight")
    np.testing.assert_allclose(lam.sum(axis=0), 1., atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(area.sum(), np.pi*(b-a)*(a+b), rtol=1.e-13)
    return sub, lam


def corners(values, bearings, steps, lam):
    """Move positive subcell masses at log scale to their four parent vertices."""
    folded = values.reshape(steps, bearings, steps, -1).transpose(1, 0, 2, 3)
    rows = folded.reshape(bearings, steps*steps, -1)
    maximum = rows.max(axis=1)
    # Upper rounding of tiny relative terms, as in the original moment calculation.
    fractions = np.exp(np.maximum(rows-maximum[:, None, :], -700.))
    amounts = np.log(lam @ fractions)+maximum[:, None, :]
    bottom = np.logaddexp(amounts[:, 0], np.roll(amounts[:, 1], 1, axis=0))
    top = np.logaddexp(amounts[:, 2], np.roll(amounts[:, 3], 1, axis=0))
    return bottom, top


def weights(grid, scale, continuation, steps, *, check_nested=False):
    """Transport integrals by vertex. Adjacent cells contribute to the same angular vertex."""
    if check_nested and steps % 2:
        raise ValueError("Checking a dyadic parent requires even subdivisions")
    sums, rows = [], []
    prior = None
    max_error = -np.inf
    weight_error = 0.
    for a, b in zip(grid.edges[:-1], grid.edges[1:], strict=True):
        sub, lam = refinement(a, b, grid.count, steps)
        values = transport_ceiling(sub, scale, continuation)
        if check_nested:
            coarse, _ = refinement(a, b, grid.count, steps//2)
            limits = transport_ceiling(coarse, scale, continuation)
            pieces = values.reshape(steps//2, 2, grid.count*steps//2, 2, -1)
            largest = np.max(pieces, axis=(1, 3)).reshape(limits.shape)
            max_error = max(max_error, np.max(largest-limits))
            if not np.isfinite(max_error) or max_error > TOL:
                raise ArithmeticError("Transport ceiling increased on refinement")
        values += np.log(sub.area*1.e-5)[:, None]
        sums.append(logsumexp(values, axis=0))
        bottom, top = corners(values, grid.count, steps, lam)
        restored = logsumexp(np.logaddexp(bottom, top), axis=0)
        weight_error = max(weight_error, np.max(np.abs(restored-sums[-1])))
        np.testing.assert_allclose(restored, sums[-1], atol=TOL, rtol=0.)
        rows.append(bottom if prior is None else np.logaddexp(prior, bottom))
        prior = top
    result = np.vstack([*rows, prior])
    direct = logsumexp(np.stack(sums), axis=0)
    np.testing.assert_allclose(logsumexp(result, axis=0), direct, atol=1.e-10, rtol=0.)
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite vertex contributions")
    return result, direct, weight_error, max_error if check_nested else None


def vertex_subset(coarse, fine):
    """Refining subintervals can only reduce each incident interpolation error box."""
    c, d, original = coarse
    x, y, repeated = fine
    np.testing.assert_array_equal(original, repeated)
    error = np.max(np.abs(c-x)+y-d)
    if not np.isfinite(error) or error > TOL:
        raise ArithmeticError("A signed interpolation remainder grew on refinement")
    return error
