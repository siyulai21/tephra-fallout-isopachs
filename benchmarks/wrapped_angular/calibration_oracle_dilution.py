"""Angular template integrals and residual limits for the continuum relaxation."""

import numpy as np

from src.empirical_isopach.models.wrapped_angular.geometry import SCALES, transported_mean
from .calibration_design import EARTH, FIELDS, polar, true_log_cm
from .calibration_oracle import ORDERS
from .calibration_oracle_cells import (
    MODEL_STEPS, Cells, average, density, from_density, subcentres,
)
from .calibration_receipts import require

MODEL_DIAMETER = 2.*6371.007180918
ECCENTRICITIES = (.6, .9, .98)
TEMPLATES = 4*3*49


def term_counts(context):
    """Count every nonzero cubic and linear-deflection logarithm in the template."""
    active = np.asarray(context.upwind_variance) > 0.
    counts = np.zeros((4, 3, 49), dtype=int)
    counts[:, :, 1:] = np.tile(active, 3)
    counts[:, 1:, 1:] += 1
    return counts.ravel()


def model_error(cells, context, steps=MODEL_STEPS):
    return cells.error(200., 147., steps)*term_counts(context)


def log_term(amplitude, deflection_power, steps):
    """Average one -3 log(1+A d^j) term, before combining dilution blocks."""
    raw = amplitude[:, None]*deflection_power
    np.log1p(raw, out=raw)
    return -3.*average(raw, steps)


def terms(radii, bearings, steps, context):
    """Return all 588 angular templates in the registered scale and block order.

    Each transported bearing is an exact number of cells from north.
    A rotation by that offset permutes the columns of the integrated
    template. The cubic strength still depends on the transported bearing.
    """
    n, m = len(radii)//steps, len(bearings)//steps
    require(m % 16 == 0 and n*steps == len(radii) and m*steps == len(bearings),
            "Grid does not preserve transport bearings")
    unresolved = np.asarray(context.upwind_variance)
    require(unresolved.shape == (16,) and (unresolved >= 0.).all() and (unresolved <= 1.).all(),
            "Invalid upwind variance")
    templates = np.zeros((4, 3, 49, n, m))
    cos = np.cos(bearings)
    rim = np.sqrt(1.-(radii/MODEL_DIAMETER)**2)
    for i, scale in enumerate(SCALES):
        q = np.hypot(radii, scale)
        u = scale/q
        d = 1.-np.outer(radii/q*rim, cos)
        cube = d*d*d
        for j, e in enumerate(ECCENTRICITIES):
            long = (1.-u)*(e/(1.-e))
            finite = long*u
            extra = np.stack((np.zeros((n, m)), log_term(finite, d, steps), log_term(long, d, steps)))
            for k, strength in enumerate(unresolved):
                common = log_term(finite*(strength/8.), cube, steps)
                full = common[None, :, :]+extra
                templates[i, :, 1+j*16+k] = np.roll(full, k*(m//16), axis=-1)
    return templates.reshape(TEMPLATES, n, m).transpose(1, 2, 0)


def model_chunk(cells, orientation, context, start, stop, steps=MODEL_STEPS):
    radii = np.exp(subcentres(cells.logs[start:stop+1], steps))
    angles = orientation+subcentres(cells.angles, steps)
    return terms(radii, angles, steps, context)


def harmonics(angles, order):
    columns = [np.ones_like(angles)]
    for k in range(1, order+1):
        columns.extend((np.cos(k*angles), np.sin(k*angles)))
    return np.column_stack(columns)


def formula_checks(orientation, contexts):
    """Challenge both independent analytic evaluators on the registered check rings."""
    radii = np.array([3., 30., 300., 900.])
    relative = (np.arange(48)+.5)*(2.*np.pi/48.)
    angles = orientation+relative
    points = polar(np.repeat(radii, len(angles)), np.tile(angles, len(radii)))
    truth = []
    for name in FIELDS:
        independent = from_density(name, density(name, radii, relative), radii)
        truth.append(float(np.abs(independent.ravel()-true_log_cm(name, points, orientation)).max()))
    values = terms(radii, angles, 1, contexts[0]).transpose(2, 0, 1).reshape(4, 3, 49, 4, 48)
    ring = harmonics(angles, 1)
    projector = (ring/(ring*ring).sum(axis=0)) @ ring.T
    discrepancies = np.zeros((len(contexts), len(SCALES)))
    for j, context in enumerate(contexts):
        for i, scale in enumerate(SCALES):
            model = transported_mean(points, EARTH.axis_scale, scale, context).reshape(3, 6, 49, 4, 48)
            difference = (model-values[i, :, None]).reshape(-1, 48)
            discrepancies[j, i] = np.abs(difference-difference @ projector).max()
    return dict(truth=truth, mean=discrepancies.tolist())


def projection(weights, values, order):
    """Evaluate a feasible residual and bound the excess over the projection optimum.

    The weighted original design is used in both the explicit residual and
    the gradient. Only the coefficient solve uses unit column lengths.
    """
    rings, bearings = weights.shape
    require(bearings > 2*order and values.shape[:2] == (rings, bearings)
            and values.ndim == 3 and np.all(weights > 0.), "Invalid weighted Fourier system")
    theta = (np.arange(bearings)+.5)*(2.*np.pi/bearings)
    root = np.sqrt(weights)[:, :, None]
    x = root*harmonics(theta, order)
    lengths = np.linalg.norm(x, axis=1)
    q, r = np.linalg.qr(x/lengths[:, None, :], mode="reduced")
    d = root*values
    beta = np.linalg.solve(r, q.swapaxes(1, 2) @ d)/lengths[:, :, None]
    residual = d-x @ beta
    gradient = x.swapaxes(1, 2) @ residual
    square = np.einsum("rmi,rmi->i", residual, residual)
    factor = 2./(bearings*weights.min(axis=1))
    allowance = np.einsum("rki,rki,r->i", gradient, gradient, factor)
    return square, allowance, float(np.linalg.cond(r).max())


def manufactured():
    """A ninth harmonic in uniform mass with an analytic optimum in both spaces."""
    cells = Cells(6, 32)
    weights = np.full((cells.rings, cells.bearings), 1./(cells.rings*cells.bearings))
    z = subcentres(cells.logs, 1)[:, None]
    a = subcentres(cells.angles, 1)

    def sinc(x):
        return np.sin(x)/x

    exact = (z*z+cells.h**2/12.+np.sin(z)*sinc(.5*cells.h)*np.cos(3.*a)*sinc(1.5*cells.b)
             +.25*np.cos(9.*a)*sinc(4.5*cells.b))
    steps = MODEL_STEPS
    sub = subcentres(cells.logs, steps)[:, None]
    angle = subcentres(cells.angles, steps)
    approx = average(sub*sub+np.sin(sub)*np.cos(3.*angle)+.25*np.cos(9.*angle), steps)
    eps = cells.error(3., 9.+81./4., steps)
    optimum = .25/np.sqrt(2.)
    expected = optimum*sinc(4.5*cells.b)
    results = []
    for order in ORDERS:
        r2, rho2, condition = projection(weights, np.stack((exact, approx), axis=2), order)
        observed, estimate = np.sqrt(r2)
        low, high = estimate-np.sqrt(rho2[1])-eps, estimate+eps
        passed = abs(observed-expected) <= 1.e-12 and low-1.e-12 <= expected <= high+1.e-12
        results.append(dict(order=order, continuous=optimum, discrete=expected, exact_projection=observed,
                            midpoint=estimate, lower=low, upper=high, condition=condition, passed=bool(passed)))
    return results
