"""Gaussian conditioning and one low-rank dominating proposal for a common log shift."""

from dataclasses import dataclass
from math import hypot, log, log1p, pi, sqrt

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp, ndtr

from .calibration_component_interpolation import CURVATURE, TOL, node
from .calibration_marginal_gaussian import completion
from .calibration_receipts import require
from .calibration_tilt import log_mass, proposal


def discrepancy(x, y, *, log_values=False):
    diff = np.abs(x-y)
    tol = TOL+(1.e-10*np.abs(y) if log_values else 0.)
    require(np.all(np.isfinite(diff)) and np.all(diff <= tol), "Gaussian control discrepancy")
    return float(np.max(diff, initial=0.))


def lower(l, x):
    return solve_triangular(l, x, lower=True)


@dataclass
class Conditioned:
    origin: float
    point: np.ndarray
    gradient: np.ndarray
    curvature: float
    event: np.ndarray
    direction: np.ndarray
    covariance: np.ndarray
    expected: np.ndarray
    shift: np.ndarray
    response: np.ndarray
    variance: np.ndarray

    def likelihood(self, u):
        d = u-self.origin
        return self.point+d*self.gradient-.5*d*d*self.curvature


def condition(values, selected, point_mean, event_mean, target_mean, k, cross, margin, prior, origin):
    """Points first, then event rows. The prior includes the covariance and shape weights."""
    n, ne, nt = len(values), event_mean.shape[1], len(margin)
    shapes = len(point_mean)
    require(isinstance(selected, np.ndarray) and selected.shape == (n,) and np.isin(selected, [0., 1.]).all()
            and n and ne and nt and point_mean.shape == (shapes, n) and event_mean.shape == (shapes, ne)
            and target_mean.shape == (shapes, nt) and k.shape == (n+ne, n+ne)
            and cross.shape == (n+ne, nt) and prior.shape == (shapes,)
            and np.allclose(k, k.T, rtol=0., atol=1.e-12), "Unexpected Gaussian dimensions")
    factor = np.linalg.cholesky(k[:n, :n])
    residual = values+origin*selected-point_mean
    whitened, vector = lower(factor, residual.T), lower(factor, selected)
    event, target = lower(factor, k[:n, n:]), lower(factor, cross[:n])
    point = prior-.5*(n*log(2*pi)+np.sum(whitened**2, axis=0))-np.log(factor.diagonal()).sum()
    covariance = k[n:, n:]-event.T@event
    response = cross[n:]-event.T@target
    projection = lower(np.linalg.cholesky(covariance), response)
    variance = margin-np.sum(target**2, axis=0)-np.sum(projection**2, axis=0)
    require(np.all(variance > 0.), "Degenerate test-bed variance")
    return Conditioned(origin, point, -whitened.T@vector, float(vector@vector),
                       event_mean+whitened.T@event, vector@event, covariance,
                       target_mean+whitened.T@target, vector@target, response, variance)


@dataclass
class Event:
    """Attributes used by the prior independent completion checker."""

    event: np.ndarray
    factor: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    mean: np.ndarray
    innovation: np.ndarray


@dataclass
class Proposal:
    conditional: Conditioned
    panel: object
    event: Event
    order: np.ndarray
    transform: np.ndarray
    projection: np.ndarray
    direction: np.ndarray
    norm: float
    x: float
    determinant_change: float

    def bound(self, u):
        if self.x == 0.:
            require(u == self.conditional.origin or self.norm == 0., "Missing proposal inflation")
            return 0.
        b = self.norm*(u-self.conditional.origin)
        return .5*(log1p(self.x)+b*b/self.x)

    def log_weights(self, u):
        return self.conditional.likelihood(u)+self.panel.log_upper+self.bound(u)

    def completed(self, rows, u, broad):
        """Ordinary conditional mean and log density ratio divided by the known envelope."""
        law = self.conditional
        shift = u-law.origin
        standard = broad@self.transform.T
        actual = standard-shift*self.direction
        change = .5*(self.determinant_change+np.sum(broad*broad-actual*actual, axis=1))
        if self.x:
            along = standard@(self.direction/self.norm)
            scale = sqrt(self.x/(1+self.x))
            correction = -.5*(scale*along-(shift*self.norm)/scale)**2
        else:
            correction = np.zeros(len(rows))
        err = discrepancy(self.bound(u)+correction, change, log_values=True)
        expected = law.expected[rows]+shift*law.shift+actual@self.projection
        return expected, correction, err

    def draw(self, u, rows, uniforms, thresholds):
        z, initial, sampling_error, violation = completion(self.event, self.panel, rows, uniforms)
        expected, adjustment, error = self.completed(rows, u, z)
        ratios = initial+adjustment
        values = ndtr((expected-thresholds)/np.sqrt(self.conditional.variance))
        require(np.isfinite(ratios).all() and ratios.max() <= 0.
                and np.all((0. <= values) & (values <= 1.)), "Invalid completed draw")
        return ratios, values, np.array([sampling_error, violation, error])


def prepare(law, lo, hi, ids, broaden):
    """One shift family per covariance group. Direct controls have zero inflation."""
    s = law.covariance
    width = len(s)
    require(lo.shape == hi.shape == ids.shape == (width,) and np.all(lo < hi)
            and len(np.unique(ids)) == width and (not broaden or law.origin == node(32)),
            "Changed bounded-report roster")
    base = np.linalg.cholesky(s)
    h = float(np.linalg.norm(lower(base, law.direction)))
    delta = h*node(32) if broaden else 0.
    x = .5*delta*(delta+hypot(delta, 2.))
    inflated = s.copy()
    if x:
        v = law.direction/h
        inflated += x*np.outer(v, v)
    sd = np.sqrt(inflated.diagonal())
    lp = log_mass((lo-law.event)/sd, (hi-law.event)/sd)
    order = np.lexsort((ids, logsumexp(lp+law.point[:, None], axis=0)))
    current = law.event[:, order]
    a, b = lo[order], hi[order]
    l = np.linalg.cholesky(s[np.ix_(order, order)])
    wide = np.linalg.cholesky(inflated[np.ix_(order, order)])
    lower_limits = (a-current)/wide.diagonal()
    upper_limits = (b-current)/wide.diagonal()
    r = np.tril(wide/wide.diagonal()[:, None], -1)
    panel = proposal(lower_limits, upper_limits, r)
    event = Event(current, wide, a, b, np.zeros_like(current), np.eye(width))
    direction = lower(l, law.direction[order])
    norm = float(np.linalg.norm(direction))
    discrepancy(h, norm)
    transform = lower(l, wide)
    sign, difference = np.linalg.slogdet(transform)
    require(sign == 1. and abs(2*difference-log1p(x)) <= TOL, "Wrong proposal determinant")
    response = lower(l, law.response[order])
    return Proposal(law, panel, event, order, transform, response, direction, norm, x, float(2*difference))


def check_curvature(k, cross, margin, z, variance_floor):
    """Upper bound on each augmented precision quadratic, including solve residuals."""
    full = np.linalg.cholesky(k)
    require(np.isfinite(full).all() and variance_floor > 0., "Invalid observation covariance")
    sol = np.linalg.solve(k, np.column_stack([z, cross]))
    alpha, beta = sol[:, 0], sol[:, 1:]
    variance = margin-np.sum(cross*beta, axis=0)
    require(np.all(variance >= variance_floor-TOL) and np.all(variance > 0.), "Missing test noise")
    w = -(alpha@cross)/variance
    a = alpha[:, None]-beta*w
    r = z[:, None]-k@a-cross*w
    t = -np.sum(cross*a, axis=0)-margin*w
    formula = z@alpha+(alpha@cross)**2/variance
    direct = z@a
    slack = (np.sum(r*r, axis=0)+t**2)/variance_floor
    # 2z^Tw - w^TKw + ||z-Kw||²/v with the appended target coordinate.
    majorant = direct+np.sum(r*a, axis=0)+t*w+slack
    discrepancy(direct, formula)
    discrepancy(majorant, formula)
    require(max(float(z@alpha), float(majorant.max())) <= CURVATURE+TOL, "Curvature limit violated")
    return dict(training_curvature=float(z@alpha), largest_curvature=float(majorant.max()),
                curvature_slack=float(slack.max()))
