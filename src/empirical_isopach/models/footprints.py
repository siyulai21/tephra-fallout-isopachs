"""Phase-specific nested fallout footprints, independent of sequence geometry."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from ..core.earth import EarthDomain
from ..core.likelihood import censored_terms
from ..core.validation import valid_training
from .wrapped_angular.gap_thinning import Gap
from .wrapped_angular.parsimonious import RegionalFlanks

LOG2 = np.log(2.)


def event(data, mu):
    """Log-cm discrepancy and score derivative, with threshold fits for minima."""
    sd = np.hypot(LOG2, data.log_sd)
    loss = .5*((mu-data.log_value)/sd)**2 + np.log(sd*np.sqrt(2*np.pi))
    grad = (mu-data.log_value)/sd**2
    m = data.censored
    if m.any():
        loss[m], grad[m], _ = censored_terms(
            mu[m], data.log_value[m], sd[m], data.lower_censored[m], data.interval_log_upper[m])
    return loss, grad


def _chart(xy, earth):
    return np.asarray(xy) * [1 / earth.axis_scale, earth.axis_scale]


def profile(x, params, *, derivative=False):
    """Each distance is a norm minus a linear form. Their powered sum is convex."""
    peak, inner, outer = params[:3]
    r2 = (x*x).sum(axis=1)
    w = x @ params[7:9]
    terms = []
    if derivative:
        jac = np.zeros((len(x), 9))
    for i, length, power in ((3, inner, 1), (5, outer, 3)):
        v = x @ params[i:i+2]
        norm = np.sqrt(r2 + v*v + w*w)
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
    value = peak - 2.*np.log(z)
    if not derivative:
        return value
    jac *= -2. / z[:, None]
    jac[:, 0] = 1.
    return value, jac


def _penalty(data, earth, scale):
    """Integrate exposure to the phase's own empty bearings. No invented sites."""
    theta = np.arange(48)*np.pi/24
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


@dataclass(frozen=True)
class Shape:
    earth: EarthDomain
    params: np.ndarray

    def log_cm(self, xy):
        return profile(_chart(xy, self.earth), self.params)


def supported(data):
    """A map needs its own positive observations, spread in radius and bearing."""
    xy = np.unique(data.xy[~data.censored | data.interval], axis=0)
    bounded = data.xy[(~data.censored & ~data.reported_minimum) | data.interval]
    return (valid_training(data) and len(xy) >= 8 and len(np.unique(bounded, axis=0)) >= 4
            and np.ptp(np.linalg.norm(xy, axis=1)) > 0.)


def infer(data, earth, *, bisector=None):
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
    n = len(axes)
    target = np.log(scale)
    peak = np.median(data.log_value[positive]) + 2.
    anchor = np.array([[peak, target-1., target+.5, *u, *u, 0., 0.] for u in axes])
    sigma = np.array([2., 1.2, .9, 1.1, 1.1, 1.1, 1.1, 1., 1.])
    nodes, log_area, pressure, unsupported, pole = _penalty(data, earth, scale)

    def objective(flat):
        p = flat.reshape(n, -1)
        grad = (p-anchor)/sigma**2
        loss = .5*np.sum(((p-anchor)/sigma)**2)
        predictions, jac = zip(*(profile(x, q, derivative=True) for q in p), strict=True)
        z = np.asarray(predictions)
        total = logsumexp(z, axis=0)
        row, score = event(data, total)
        loss += row.sum()
        for j, q in enumerate(p):
            grad[j] += (score*np.exp(z[j]-total)) @ jac[j]
            turns = q[3:5]-q[5:7]
            loss += .5*turns @ turns
            grad[j, 3:5] += turns
            grad[j, 5:7] -= turns
            ln, slope = profile(nodes, q, derivative=True)
            if pressure.any():
                weights = softmax(ln+log_area)
                risk = weights @ pressure
                loss += 12.*risk
                grad[j] += 12.*(weights*(pressure-risk)) @ slope
            if unsupported.any():
                # Average over external rings, where a misplaced axis can
                # be invisible to a penalty weighted by integrated volume.
                m = len(unsupported)
                weights = softmax(ln.reshape(-1, m)[-5:], axis=1)
                risk = weights @ unsupported
                loss += 36.*risk.mean()
                contrast = weights*(unsupported-risk[:, None])
                grad[j] += 36./len(risk)*contrast.ravel() @ slope[-contrast.size:]
        return loss, grad.ravel()

    fits = []
    for gain in (1., 2., 3.):
        initial = anchor.copy()
        axis = pole[None, :] if gain == 3. and n == 1 else axes
        initial[:, 3:7] = np.tile(axis, (1, 2))*gain
        initial[:, 7:] = axis[:, ::-1] * [-.6, .6]
        bounds = [(-14., 14.), (target-6., target+4.), (target-4., target+4.),
                  *[(-5., 5.)]*6]*n
        result = minimize(objective, initial.ravel(), jac=True, bounds=bounds,
                          method="L-BFGS-B", options={"ftol": 1.e-11, "maxiter": 400})
        if result.success and np.isfinite(result.fun):
            fits.append(result)
    if not fits:
        raise ArithmeticError("Phase shape optimization failed")
    params = min(fits, key=lambda fit: fit.fun).x.reshape(n, -1)
    if n == 2:
        order = (params[:, 3:5]+params[:, 5:7]) @ normal
        if not (order.min() < 0. < order.max()):
            raise ValueError("Both fitted directions lie on one side of the proposed split")
        params = params[np.argsort(-order)]
    return tuple(Shape(earth, q) for q in params)
