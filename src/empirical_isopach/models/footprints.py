"""Phase-specific nested fallout footprints, independent of sequence geometry."""
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from ..core.observations import Observations
from ..core.earth import EarthDomain
from ..core.likelihood import censored_terms
from ..core.validation import valid_training
from .phase_flanks import Guard
from .ring_support import RingSupport
from .wrapped_angular.gap_thinning import Gap
from .wrapped_angular.parsimonious import RegionalFlanks

if TYPE_CHECKING:
    from .phase_core import Core
    from .phase_transport import Transport

LOG2 = np.log(2.)
BEARINGS = 48
OUTER_RINGS = 5


@dataclass
class FieldEvidence(Observations):
    """Keep the positive support mask independent of the likelihood.

    A measured subtotal in an incomplete section gives information on the
    shape of the exposed deposit. A reported lower limit is a survival event.
    Neither has a finite upper bound for the complete deposit.
    """

    subtotals: frozenset = frozenset()
    anchor_weight: float = 0.
    width: float = LOG2

    @classmethod
    def from_rows(cls, data, subtotals=None):
        finite = (~data.censored & ~data.reported_minimum) | data.interval
        n = len(np.unique(data.xy[finite], axis=0))
        # Design scales in natural log thickness. Missing whole units can
        # hide more than incomplete recovery within an identified bed.
        package = subtotals is None
        width = LOG2 * (.5 if package else 1.)
        return cls(**vars(data), subtotals=frozenset(() if package else subtotals),
                   anchor_weight=1. if package else 8./(8.+n), width=width)


def _exposure(delta, sd, width=LOG2):
    """Integrate a nonnegative missing log ratio against log-bed scatter.

    If D = log(total / exposed) ~ |N(0, width²)| and the field residual
    has sd s, the density of prediction minus log exposed thickness is
    2 phi(delta/h) Phi(width*delta/(s*h))/h with h²=s²+width².
    """
    h = np.hypot(sd, width)
    tail, slope, _ = censored_terms(delta, np.zeros_like(delta), sd*h/width, True)
    return tail + .5*(delta/h)**2 + np.log(h * np.sqrt(np.pi/2)), slope + delta/h**2


def event(data, mu, *, robust=None):
    """Score encoded events. Restore marked minima with reported_bounds() for survival."""
    if isinstance(data, FieldEvidence) and data.reported_minimum.any():
        loss, grad = event(data.reported_bounds(), mu, robust=robust)
        m = data.reported_minimum
        missing, derivative = _exposure(
            mu[m]-data.log_value[m], np.hypot(LOG2, data.log_sd[m]), data.width)
        w = np.where(np.isin(data.row_ids[m], tuple(data.subtotals)), 1., data.anchor_weight)
        loss[m] += w*(missing-loss[m])
        grad[m] += w*(derivative-grad[m])
        return loss, grad
    sd = np.hypot(LOG2, data.log_sd)
    loss = .5*((mu-data.log_value)/sd)**2 + np.log(sd*np.sqrt(2*np.pi))
    grad = (mu-data.log_value)/sd**2
    m = data.censored
    if robust is not None:
        delta = (mu[~m]-data.log_value[~m])/sd[~m]
        ratio = np.hypot(1., delta / robust)
        loss[~m] = robust**2 * (ratio-1.)
        grad[~m] /= ratio
    if m.any():
        loss[m], grad[m], _ = censored_terms(
            mu[m], data.log_value[m], sd[m], data.lower_censored[m], data.interval_log_upper[m])
    return loss, grad


def _chart(xy, earth):
    return np.asarray(xy) * [1 / earth.axis_scale, earth.axis_scale]


def profile(x, params, *, derivative=False, pooled=False, guard=None):
    """Each distance is a norm minus a linear form. Their powered sum is convex."""
    peak, inner, outer = params[:3]
    r2 = (x*x).sum(axis=1)
    w = x @ params[7:9]
    terms = []
    if derivative:
        jac = np.zeros((len(x), 9))
    for i, length, power in ((3, inner, 1), (5, outer, 3)):
        v = x @ params[i:i+2]
        squared = r2 + v*v + w*w
        if guard is not None and power == 3:
            squared += guard.squared(x)
        norm = np.sqrt(squared)
        distance = (norm-v)*np.exp(-length)
        term = distance**power
        terms.append(term)
        if derivative:
            safe = np.where(norm > 0., norm, 1.)
            slope = power*term
            jac[:, 1 if i == 3 else 2] = -slope
            jac[:, i:i+2] = -x*(slope/safe)[:, None]
            jac[:, 7:] += x*(power*distance**(power-1)*np.exp(-length)*w/safe)[:, None]
    z = 1. + terms[0] + terms[1]
    t = np.log(z)
    # A second log slope lets a directly observed unit carry finer fallout.
    # Do not fit that extra tail in either of two unlabelled components.
    value = peak - 2.*t
    slope = 2.
    if not pooled:
        contrast = 2. - .42
        value += contrast*(np.logaddexp(0., 2*(t-2.)) - np.logaddexp(0., -4.))/2.
        slope -= contrast/(1. + np.exp(-2*(t-2.)))
    if not derivative:
        return value
    jac *= (-slope / z)[:, None]
    jac[:, 0] = 1.
    return value, jac


def _penalty(data, earth, scale):
    """Integrate exposure to the phase's own empty bearings. No invented sites."""
    theta = np.arange(BEARINGS)*(2*np.pi/BEARINGS)
    u = np.c_[np.sin(theta), np.cos(theta)]
    r = np.geomspace(.25*scale, min(8*scale, earth.rho_max), 9)
    x = (r[:, None, None]*u).reshape(-1, 2)
    xy = x * [earth.axis_scale, 1/earth.axis_scale]
    flanks = RegionalFlanks.from_training(data, earth.vent_latitude)
    cost = flanks.pressure(xy)/np.log(32.)
    gap = Gap.from_training(data.xy, earth)
    if gap is not None:
        shift, _ = gap.adjustment(xy, np.zeros(len(x)), np.zeros(len(x)))
        cost -= shift/LOG2
    # Look for long, unsupported excursions even for a low-mass outer tail.
    # Outside a 30-degree neighbourhood of each positive ray, angle alone
    # gives only a soft preference, never a zero-thickness observation.
    pts = _chart(data.xy[~data.censored | data.interval], earth)
    rpos = np.linalg.norm(pts, axis=1)
    keep = rpos > 0.
    rays = pts[keep]
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    unsupported = np.maximum(0., np.cos(np.pi/6) - (u @ rays.T).max(axis=1))
    # Downweight proximal clusters. Preserve weak evidence in other sectors.
    weight = rpos[keep]*np.exp(.5*data.log_value[~data.censored | data.interval][keep])
    pole = np.average(rays, weights=weight, axis=0)
    penalty = np.maximum(0., np.linalg.norm(pole)*np.cos(np.pi/4) - u @ pole)
    return x, np.repeat(2*np.log(r), len(theta)), cost, unsupported + penalty, pole


def taper(raw, threshold):
    """Smoothly steepen the unobserved tail, with derivative in log cm."""
    delta = np.maximum(0., threshold - raw)
    return raw - 1.8 * delta*delta / (1.+delta), 1. + 1.8*(1.-1./(1.+delta)**2)


@dataclass(frozen=True)
class Shape:
    earth: EarthDomain
    params: np.ndarray
    taper_log_cm: float
    pooled: bool
    guard: Guard | None = None
    transport: "Transport | None" = None
    proposed_indent_deg: float | None = None
    proposed_peak_log_gain: float | None = None
    core: "Core | None" = None

    def log_cm(self, xy):
        raw = profile(_chart(xy, self.earth), self.params, pooled=self.pooled, guard=self.guard)
        if self.pooled:
            return raw
        result = taper(raw, self.taper_log_cm)[0]
        if self.transport is not None:
            result += self.transport.change(_chart(xy, self.earth))
        if self.core is not None:
            result += self.core.change(self.earth.rho(xy), result)
        return result


def supported(data):
    """A map needs its own positive observations, spread in radius and bearing."""
    xy = np.unique(data.xy[~data.censored | data.interval], axis=0)
    if isinstance(data, FieldEvidence):
        return (len(xy) >= 8 and np.linalg.matrix_rank(xy-xy.mean(axis=0)) == 2
                and np.ptp(np.linalg.norm(xy, axis=1)) > 0.)
    bounded = data.xy[(~data.censored & ~data.reported_minimum) | data.interval]
    return (valid_training(data) and len(xy) >= 8 and len(np.unique(bounded, axis=0)) >= 4
            and np.ptp(np.linalg.norm(xy, axis=1)) > 0.)


def _second(rings):
    return np.roll(rings, 1, axis=1) + np.roll(rings, -1, axis=1) - 2.*rings


def _saddle(logs, weight):
    """Penalize angular troughs of the pooled thickness, allowing broad lobes."""
    total = logsumexp(logs, axis=0)
    trough = np.maximum(0., _second(total.reshape(-1, BEARINGS)))
    # The periodic second-difference matrix is symmetric.
    gradient = weight*_second(trough).ravel()*np.exp(logs-total)
    return .5*weight*np.sum(trough**2), gradient


def _pooled_ring_score(rings, logs):
    """Differentiate one observed package constraint through its latent lobes."""
    total = np.logaddexp(*logs)
    loss, contrast = rings.score(total)
    shares = np.exp(logs[:, -contrast.size:] - total[-contrast.size:])
    return loss, shares * contrast


def infer(data, earth, *, bisector=None, conditional=None, ring_support=False):
    """A pooled unit enters once via its log sum. Bearings are scenario labels."""
    if not supported(data):
        raise ValueError("Insufficient direct phase support")
    x = _chart(data.xy, earth)
    positive = ~data.censored | data.interval
    r = np.linalg.norm(x, axis=1)
    ids = positive & (r > 0)
    scale = np.median(r[ids])
    direction = x[ids] / r[ids, None]
    centre = direction.mean(axis=0)
    if bisector is not None:
        if not np.isfinite(bisector):
            raise ValueError("A lobe split needs a finite bisector")
        a = np.deg2rad(bisector)
        normal = np.array([np.cos(a), -np.sin(a)])
        sides = np.unique(direction, axis=0) @ normal
        if min((sides > 1.e-10).sum(), (sides < -1.e-10).sum()) < 4:
            raise ValueError("Need positive support on both sides of the proposed split")
        start_angles = a + np.array([1., -1.])*np.pi/4
        axes = np.c_[np.sin(start_angles), np.cos(start_angles)]
    else:
        axes = centre[None, :]
    # Downweight the bridge penalty if few rays constrain the pooled bed.
    smoothing = len(direction)**2 / (len(direction) + 2*BEARINGS)
    n = len(axes)
    target = np.log(scale)
    peak = np.median(data.log_value[positive]) + 2.
    anchor = np.array([[peak, target-1., target+.5, *u, *u, 0., 0.] for u in axes])
    sigma = np.array([2., 1.2, .9, 1.1, 1.1, 1.1, 1.1, 1., 1.])
    nodes, log_area, pressure, unsupported, pole = _penalty(data, earth, scale)
    if ring_support and conditional is not None:
        raise ValueError("Ring support requires a directly observed field or package")
    # Positive excesses can guide the geometry of an unresolved component.
    # Score the original section endpoints against the sum, including sites
    # where the frozen subtotal already meets or exceeds the observation.
    values = data.log_value[positive]
    threshold = min(np.log(12.), values.min(), values.max()-np.log(10.))
    if conditional is None:
        scored, background = data, -np.inf
    else:
        scored, background = conditional.data, conditional.background
        if n != 1 or np.shape(background) != (len(scored.xy),) or not np.isfinite(background).all():
            raise ValueError("Expected a finite subtotal at each scored section for one component")
        x = _chart(scored.xy, earth)

    position_weight = 1.
    if isinstance(scored, FieldEvidence):
        _, inverse, count = np.unique(scored.xy, axis=0, return_counts=True, return_inverse=True)
        position_weight = 1./count[inverse.ravel()]

    def objective(flat, rings):
        p = flat.reshape(n, -1)
        grad = (p-anchor)/sigma**2
        loss = .5*np.sum(((p-anchor)/sigma)**2)
        if conditional is None:
            predictions, jac = zip(*(profile(x, q, derivative=True, pooled=n == 2) for q in p), strict=True)
        else:
            prediction, derivative = conditional.response(x, p[0], threshold)
            predictions, jac = (prediction,), (derivative,)
        z = np.asarray(predictions)
        total = np.logaddexp(logsumexp(z, axis=0), background)
        row, score = event(scored, total, robust=1. if n == 1 else None)
        samples = [profile(nodes, q, derivative=True, pooled=n == 2) for q in p]
        loss += (row * position_weight).sum()
        score *= position_weight
        if rings is not None and n == 2:
            risk, contrasts = _pooled_ring_score(rings, np.array([v for v, _ in samples]))
            loss += risk
            for j, (_, slope) in enumerate(samples):
                grad[j] += contrasts[j] @ slope[-contrasts.shape[1]:]
        for j, q in enumerate(p):
            grad[j] += (score*np.exp(z[j]-total)) @ jac[j]
            turns = q[3:5]-q[5:7]
            loss += .5*turns @ turns
            grad[j, 3:5] += turns
            grad[j, 5:7] -= turns
            ln, slope = samples[j]
            if n == 2 and j == 0:
                cost, derivative = _saddle(np.array([ln, samples[1][0]]), smoothing)
                loss += cost
                grad[0] += derivative[0] @ slope
                grad[1] += derivative[1] @ samples[1][1]
            if pressure.any():
                weights = softmax(ln+log_area)
                risk = weights @ pressure
                loss += 10.*risk
                grad[j] += 10.*(weights*(pressure-risk)) @ slope
            if rings is not None and n == 1:
                risk, contrast = rings.score(ln)
                loss += risk
                grad[j] += contrast @ slope[-contrast.size:]
            if unsupported.any():
                # Average over external rings, where a misplaced axis can
                # be invisible to a penalty weighted by integrated volume.
                m = len(unsupported)
                weights = softmax(ln.reshape(-1, m)[-OUTER_RINGS:], axis=1)
                risk = weights @ unsupported
                loss += 24.*risk.mean()
                contrast = weights*(unsupported-risk[:, None])
                grad[j] += 24./len(risk)*contrast.ravel() @ slope[-contrast.size:]
        return loss, grad.ravel()

    def solve(rings=None):
        fits = []
        for gain in (1., 2., 3.):
            initial = anchor.copy()
            axis = pole[None, :] if gain == 3. and n == 1 else axes
            initial[:, 3:7] = np.tile(axis, (1, 2))*gain
            initial[:, 7:] = axis[:, ::-1] * [-.6, .6]
            bounds = [(-14., 14.), (target-6., target+4.), (target-4., target+4.),
                      *[(-5., 5.)]*6]*n
            result = minimize(objective, initial.ravel(), args=(rings,), jac=True, bounds=bounds,
                              method="L-BFGS-B", options={"ftol": 1.e-11, "maxiter": 400})
            if result.success and np.isfinite(result.fun):
                fits.append(result)
        if not fits:
            raise ArithmeticError("Phase shape optimization failed")
        return min(fits, key=lambda fit: fit.fun).x.reshape(n, -1)

    params = solve()
    if ring_support:
        # Every distinct off-vent presence can support a bearing. Only
        # measured thicknesses can identify a transverse gradient.
        measured = ids & ~data.censored & ~data.reported_minimum
        if isinstance(data, FieldEvidence):
            measured &= ~np.isin(data.row_ids, list(data.subtotals))
        outer = nodes.reshape(-1, BEARINGS, 2)[-OUTER_RINGS:]
        # Only the sum has observed bearings for a package with latent lobes.
        if n == 2:
            initial = np.logaddexp(*(profile(nodes, q, pooled=True) for q in params))
        else:
            initial = profile(nodes, params[0])
        rings = RingSupport.from_training(x[ids], x[measured], data.log_value[measured], outer, initial)
        # The added loss is nonnegative. Keep an unpenalized optimum exactly
        # when its loss is zero, avoiding optimizer noise on dispersed surveys.
        if rings.score(initial)[0] > 0.:
            params = solve(rings)
    if n == 2:
        order = (params[:, 3:5]+params[:, 5:7]) @ normal
        if not (order.min() < 0. < order.max()):
            raise ValueError("Both fitted directions lie on one side of the proposed split")
        params = params[np.argsort(-order)]
    return tuple(Shape(earth, q, threshold, n == 2) for q in params)
