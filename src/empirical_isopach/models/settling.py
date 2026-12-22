"""Advective settling with a vent-fed deposit and independently transported fallout.

The integrated kernel and priors are described in models/README.md. All
lengths are km. Thickness is in natural log cm, including predicted beds.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import i0e, i1e

from ..core.distributions import Marginals
from ..core.earth import EarthDomain
from ..core.likelihood import censored_terms

FAMILY = "advective-settling"
TAPERED = f"{FAMILY}+vent-taper"
SHARED = f"{TAPERED}+shared-thinning"
# Log vent thickness, log effective release height, log settling ratio,
# east and north wind ratios, log scatter. Penalties are in these coordinates.
CENTRE = np.log([100., 15., .02, 1., 1., .8])
WIDTH = np.array([3., 2., 2., .3, .3, .7])
WEIGHT = np.array([.95, .05])
SCATTER = np.array([1., 3.])
LOG_VOLUME_SD = np.log(100.)  # log km³, centred at zero
HEIGHT_SCALE_KM = 100.


def _chart(xy, domain):
    points = np.asarray(xy, float) * [1 / domain.axis_scale, domain.axis_scale]
    radius = np.linalg.norm(points, axis=1)
    if not np.isfinite(radius).all() or np.any(radius > domain.rho_max * (1 + 1e-12)):
        raise ValueError("Prediction outside the WGS84 equal-area chart")
    # All bearings map to one antipode. Remove directional dependence there.
    taper = np.sqrt(np.maximum(0., 1 - (radius / domain.rho_max)**2))
    taper[radius >= domain.rho_max * (1 - 1.e-14)] = 0.
    return radius, points * taper[:, None]


def _kernel(chart, theta):
    """Log first-passage density relative to the vent and its shape Jacobian."""
    radius, drift_xy = chart
    h, s = np.exp(theta[1:3])
    b = theta[3:5]
    k = np.sqrt(b @ b + s*s)
    distance = np.hypot(h, radius)
    delta = radius**2 / (distance + h)
    mu = (theta[0] + drift_xy @ b - k * delta
          + np.log1p(k * delta / (1 + k*h)) - 3 * np.log1p(delta / h))

    # For g(R) = log(1+kR) - kR - 3log(R), differentiate g(R)-g(h).
    dh = 3 * (radius / distance)**2 + (k*h)**2 * (k * delta) / ((1 + k*h) * (1 + k*distance))
    dk_over_k = -delta * (distance + h + k*distance*h) / ((1 + k*h) * (1 + k*distance))
    jac = np.column_stack((np.ones(len(mu)), dh, dk_over_k * s**2,
                           drift_xy + dk_over_k[:, None] * b))
    return mu, jac


def _log_volume(theta):
    """Log km³ and its gradient for the untapered first-passage law."""
    h, s = np.exp(theta[1:3])
    b = theta[3:5]
    k = np.hypot(np.linalg.norm(b), s)
    excess = h * (b @ b) / (k + s)  # h*(k-s), also stable near calm
    q = k*h / (1 + k*h)
    log_v = theta[0] + np.log(2*np.pi*1.e-5) + 2*theta[1] + excess - np.log1p(k*h)
    gradient = np.r_[1., 2 + excess - q, h*s*(q*s/k - 1), h*q*b/k, 0.]
    return log_v, gradient


def _bed_terms(mu, log_scatter, data, weights=None):
    """Apply one observation model to the total deposit."""
    bed_var = (SCATTER[:, None] * np.exp(log_scatter))**2
    var = bed_var + data.log_sd**2
    diff = mu - data.log_value
    loss = .5 * (np.log(2 * np.pi * var) + diff**2 / var)
    grad = diff / var
    curvature = 1 / var
    mask = data.censored
    if mask.any():
        loss[:, mask], grad[:, mask], curvature[:, mask] = censored_terms(
            mu[mask], data.log_value[mask], np.sqrt(var[:, mask]),
            data.lower_censored[mask], data.interval_log_upper[mask],
        )

    terms = np.log(WEIGHT)[:, None] - loss
    log_mass = np.logaddexp(*terms)
    responsibility = np.exp(terms - log_mass)
    if weights is None:
        total = -log_mass.sum()
    else:
        # Weight whole records after evaluating the mixture, including events.
        total = -np.dot(log_mass, weights)
        responsibility *= weights
    # Gaussian heat equation: for a density or event p, 2 d p/d var = d²p/d mu².
    scale_grad = np.sum(responsibility * bed_var * (curvature - grad**2))
    return (total, (responsibility * grad).sum(axis=0), scale_grad,
            (responsibility * curvature).sum(axis=0))


def _objective(theta, chart, data):
    mu, jac = _kernel(chart, theta)
    loss, grad, scale_grad, weight = _bed_terms(mu, theta[-1], data)
    penalty = (theta - CENTRE) / WIDTH
    value = .5 * penalty @ penalty + loss
    gradient = np.r_[grad @ jac, scale_grad] + penalty / WIDTH
    # A single sampled flank can imply an enormous deposit in the
    # opposite direction even under moderate vent and wind penalties.
    log_v, dv = _log_volume(theta)
    value += .5*(log_v / LOG_VOLUME_SD)**2
    gradient += dv * log_v / LOG_VOLUME_SD**2
    # Discourage continental-scale plateaus even if the total mass is modest.
    height2 = (np.exp(theta[1]) / HEIGHT_SCALE_KM)**2
    value += .5*height2
    gradient[1] += height2
    return value, gradient, jac, weight


@dataclass(frozen=True)
class Plume:
    domain: EarthDomain
    parameters: np.ndarray
    covariance: np.ndarray
    converged_starts: int
    at_bound: bool

    def _predict(self, chart):
        return _kernel(chart, self.parameters)

    def distribution(self, xy, noise=False, log_sd=0.):
        mu, jac = self._predict(_chart(xy, self.domain))
        shape_var = np.maximum(0., np.sum((jac @ self.covariance) * jac, axis=1))
        if not noise:
            return Marginals(np.ones(1), mu[None, :], shape_var[None, :])
        extra = np.broadcast_to(np.asarray(log_sd, float), mu.shape)
        if np.any(extra < 0):
            raise ValueError("LogSD cannot be negative")
        scatter = SCATTER[:, None] * np.exp(self.parameters[-1])
        var = shape_var + scatter**2 + extra**2
        return Marginals(WEIGHT, np.broadcast_to(mu, var.shape), var)


def check(plume):
    """Flag boundary modes and any failed optimizer starts, keeping their folds."""
    return plume.converged_starts == 3 and not plume.at_bound


def _training(data):
    if not len(data.xy):
        raise ValueError("Settling requires training observations")
    if np.any(data.lower_censored & ~data.interval):
        raise ValueError("Apply the reported-minimum fitting policy first")
    return data.canonical()


def fit_single(data, latitude):
    """Regularized single-wind baseline from PR 287."""
    data = _training(data)
    domain = EarthDomain.wgs84(latitude)
    chart = _chart(data.xy, domain)
    # Precondition the wind using survey extent, leaving the physical prior fixed.
    units = np.ones(6)
    units[3:5] = 1 / max(1., np.sqrt(np.mean(chart[0]**2)))
    bounds = [(-30., 30.), np.log([.05, 2000.]), np.log([1.e-6, 5.]),
              (None, None), (None, None), np.log([.08, 4.])]

    def objective(par):
        value, gradient, _, _ = _objective(par * units, chart, data)
        return value, gradient * units

    fits = []
    for height in (2., 20., 200.):
        start = CENTRE.copy()
        start[1:3] = np.log([height, .4 / height])
        result = minimize(objective, start / units, jac=True, method="L-BFGS-B", bounds=bounds,
                          options=dict(maxiter=600, maxls=40, ftol=1.e-11, gtol=1.e-6))
        if result.success and np.isfinite(result.fun):
            fits.append(result)
    if not fits:
        raise ArithmeticError("No converged settling fit")
    theta = min(fits, key=lambda result: result.fun).x * units
    at_bound = any(abs(x - limit) < 1.e-6 for x, pair in zip(theta, bounds, strict=True)
                   for limit in pair if limit is not None)
    _, _, jac, weight = _objective(theta, chart, data)
    # Conditional Gauss-Newton curvature, with component labels fractionally
    # assigned. This is not a posterior over separate wind regimes.
    info = jac.T @ (weight[:, None] * jac) + np.diag(WIDTH[:5]**-2)
    # Gauss-Newton term for the volume penalty and exact curvature
    # of the height penalty in log-height coordinates.
    dv = _log_volume(theta)[1][:5] / LOG_VOLUME_SD
    info += np.outer(dv, dv)
    info[1, 1] += 2 * (np.exp(theta[1]) / HEIGHT_SCALE_KM)**2
    return Plume(domain, theta, np.linalg.inv(info), len(fits), at_bound)


# Each population has log amplitude in km³, log h, log s and two wind ratios.
# The amplitude is a planar volume for ordinary first passage, and the volume
# of its calm (settling ratio k) reference for the two vent-fed populations.
_LOG_AREA = np.log(2*np.pi*1.e-5)
_CONCENTRATION = 12.
_TURN_KM = 300.
_LOG_CENTRAL_CM = np.log(60.)
_LOG_CENTRAL_SD = 2.3


def _wind_average(xy, b):
    """Log mean drift factor under von Mises wind rotation, and d/db."""
    # Average exp(dot(x, rotate(b, angle))) before taking the logarithm.
    along = _CONCENTRATION + xy @ b
    across = xy[:, 0]*b[1] - xy[:, 1]*b[0]
    norm = np.hypot(along, across)
    scaled = i0e(norm)
    drift = np.log(scaled/i0e(_CONCENTRATION)) + norm - _CONCENTRATION
    # I1(z)/(z I0(z)) tends to 1/2 at cancellation.
    factor = np.divide(i1e(norm), norm*scaled, out=np.full_like(norm, .5), where=norm > 1.e-8)
    gradient = _CONCENTRATION*xy + np.sum(xy*xy, axis=1)[:, None]*b
    return drift, factor[:, None]*gradient


def _population(chart, p, vent_fed):
    r, xy = chart
    h, s = np.exp(p[1:3])
    b = p[3:5]
    k = np.sqrt(b @ b + s*s)
    distance = np.hypot(r, h)
    if vent_fed:
        # The physical drift arm grows as R-h rather than r. This keeps a
        # shared vent maximum for these populations without clipping a map.
        drift, db = _wind_average(xy * (r/(distance+h))[:, None], b)
        vertical = h*k
    else:
        drift, db = xy @ b, xy
        vertical = h*s
    mu = (p[0] - _LOG_AREA + p[1] + np.log1p(k*distance) - 3*np.log(distance)
          + vertical - k*distance + drift)
    dh = 1. + vertical - 3*(h/distance)**2 - (h*k)**2/(1.+k*distance)
    if vent_fed:
        dh -= (h/distance)*(db @ b)
    dk = (h/k if vent_fed else 0.) - distance**2/(1+k*distance)
    ds = dk*s*s + (0. if vent_fed else vertical)
    return mu, np.column_stack((np.ones(len(r)), dh, ds, dk[:, None]*b + db))


@dataclass(frozen=True)
class _Taper:
    """Fixed from the pooled fit on the training set alone."""
    axis: np.ndarray
    scale: np.ndarray
    strength: np.ndarray

    def loss(self, chart):
        r, xy = chart
        lag = r - xy @ self.axis
        return self.strength[:, None]*np.log1p((lag / self.scale[:, None])**2)


def _vent_taper(chart, theta, resultant):
    """Confine only vent terms unusually broad relative to free transport."""
    p = theta[:15].reshape(3, 5)
    h = np.exp(p[:, 1])
    b = p[2, 3:]
    speed = np.linalg.norm(b)
    concentration = np.clip(2*np.linalg.norm(resultant) - .5, 0., 1.)
    excess = np.maximum(0., h[:2] - 2*h[2]) / (h[:2] + 2*h[2])
    if speed == 0 or concentration == 0 or not excess.any():
        return None
    s = np.exp(p[2, 2])
    z = h[2]*(b @ b)/(np.hypot(s, speed)+s)
    axis = b/speed
    r, xy = chart
    # Keep a broad shoulder for observed off-axis beds. The chart's
    # taper also gives a unique lag at the antipode.
    width = max(h[2], 1/speed, np.percentile(r - xy @ axis, 95))
    return _Taper(axis, np.maximum(width, h[:2]/4), 2*concentration*excess*z/(1+z))


def _total(chart, theta, turning, taper=None):
    """Sum thicknesses, with each log derivative weighted by its local fraction."""
    fields = [_population(chart, p, i < 2) for i, p in enumerate(theta[:15].reshape(3, 5))]
    if taper is not None:
        # Conditional on the pilot, only the local fractions change in
        # the Jacobian. Apply the loss before summing the populations.
        for i, loss in enumerate(taper.loss(chart)):
            mu, jac = fields[i]
            fields[i] = (mu - loss, jac)
    if turning:
        # A smooth rotation on each circle preserves the integral of this
        # contribution on every annulus. The other winds stay independent.
        r, xy = chart
        arm = (r - _TURN_KM)/(r + _TURN_KM)
        angle = theta[-2]*arm
        c, s = np.cos(angle), np.sin(angle)
        x, y = xy.T
        rotated = np.column_stack((c*x-s*y, s*x+c*y))
        p = theta[15:20]
        mu, jac = _population((r, rotated), p, False)
        slope = arm*(rotated[:, 0]*p[4] - rotated[:, 1]*p[3])
        fields.append((mu, np.column_stack((jac, slope))))
    total = np.logaddexp.reduce([v for v, _ in fields])
    return total, np.column_stack([j*np.exp(v-total)[:, None] for v, j in fields])


@dataclass(frozen=True)
class _SharedThinning:
    """One log loss for all populations, conditional on the tapered pilot."""
    axis: np.ndarray
    span: float
    strength: float

    def basis(self, chart, rim):
        from .wrapped_angular.reach import CORE_KM, TURN

        r, xy = chart
        fraction = np.clip(self.span/(TURN/3) - 1., 0., 1.)
        gap = fraction**2 * (3 - 2*fraction)
        q = np.hypot(r, CORE_KM)
        rear = (.5*(1 - xy @ self.axis/q))**3
        radial = (1 - CORE_KM/q) * np.maximum(0., 1 - (r/rim)**2)
        return 3*np.log1p(gap * rear * radial)


@dataclass(frozen=True)
class Populations(Plume):
    turning: bool
    taper: _Taper | None = None
    thinning: _SharedThinning | None = None

    def _predict(self, chart):
        mu, jac = _total(chart, self.parameters, self.turning, self.taper)
        if self.thinning is None:
            return mu, jac
        loss = self.thinning.basis(chart, self.domain.rho_max)
        return mu - self.thinning.strength*loss, np.column_stack((jac, -loss))


def _prior(turning):
    n = 4 if turning else 3
    heights = np.geomspace(4., 60., n)
    centre = np.zeros((n, 5))
    centre[:, 1:3] = np.log(np.column_stack((heights, .5/heights)))
    width = np.tile([5., 1.3, 1.7, .3, .3], (n, 1))
    if turning:
        width[-1, 3:] = 1.
    centre = np.r_[centre.ravel(), np.zeros(int(turning)), CENTRE[-1]]
    sd = np.r_[width.ravel(), [np.pi/6] if turning else [], WIDTH[-1]]
    precision = np.diag(1/sd**2)
    # Shrink relative log amplitudes, leaving the common scale broad.
    amplitude = 5*np.arange(n)
    precision[np.ix_(amplitude, amplitude)] += (np.eye(n)-1/n)/1.2**2
    return centre, precision


def _central_scales(p):
    """Log central cm for the calm reference and per-population derivatives."""
    h, s = np.exp(p[:, 1:3]).T
    b = p[:, 3:]
    k2 = s*s + np.sum(b*b, axis=1)
    kh = np.sqrt(k2)*h
    u = kh/(1+kh)
    central = p[:, 0] - _LOG_AREA - 2*p[:, 1] + np.log1p(kh)
    jac = np.column_stack((np.ones(len(p)), -2+u, u*s*s/k2, (u/k2)[:, None]*b))
    return central, jac


@dataclass(frozen=True)
class _Survey:
    weights: np.ndarray
    resultant: np.ndarray


def _survey(xy, domain):
    """Training bearings in the unstretched chart. A vent has no bearing."""
    points = xy * [1 / domain.axis_scale, domain.axis_scale]
    radius = np.linalg.norm(points, axis=1)
    away = radius > 0
    if not np.any(away):
        return _Survey(np.ones(len(points)), np.zeros(2))
    sites = np.unique(points[away], axis=0)
    resultant = (sites / np.linalg.norm(sites, axis=1)[:, None]).mean(axis=0)
    # Temper the influence of densely sampled transects. Repeated records
    # contribute to sampling density but vote just once per site above.
    rays = points[away] / radius[away, None]
    density = np.empty(len(points))
    density[away] = np.concatenate([
        np.exp(_CONCENTRATION * (rays[i:i+256] @ rays.T - 1)).sum(axis=1)
        for i in range(0, len(rays), 256)
    ])
    density[~away] = np.median(density[away])
    weights = np.maximum(1., density)**(-.35)
    weights = np.minimum(weights / weights.mean(), 3.)
    return _Survey(weights / weights.mean(), resultant)


def _drift_penalty(theta, turning, resultant):
    """Seven soft constraints and their Jacobian conditional on scatter."""
    p = theta[:15].reshape(3, 5)
    h, s = np.exp(p[:, 1:3]).T
    b = p[:, 3:]
    k = np.sqrt(s*s + (b*b).sum(axis=1))
    # For free drift, h(k-s) bounds log(T(x)/T(0)) from above. Relax
    # the penalty for very concentrated bearings or repeated transects.
    # The fourth wind is outside both penalties.
    concentration = min(1., np.linalg.norm(resultant))
    sd = 3. if turning else .75 * (1 + 3*concentration**16)
    z = h[2]*(b[2] @ b[2])/(k[2]+s[2])
    peak = np.zeros(len(theta)-1)
    peak[11:15] = np.r_[z, -s[2]*z/k[2], h[2]*b[2]/k[2]]

    # Pool dimensionless drifts b/(k + 1/h). A nearly balanced survey
    # supplies little evidence for a common direction.
    a = 1./(1 + 1./(h*k))
    u = b*(a/k)[:, None]
    jac = np.zeros((3, 2, len(theta)-1))
    for i, row in enumerate(jac):
        j = i*5
        row[:, j+1] = u[i]*(1-a[i])
        row[:, j+2] = -u[i]*a[i]*(s[i]/k[i])**2
        row[:, j+3:j+5] = (a[i]*np.eye(2)-np.outer(u[i], u[i]))/k[i]
    scale = (resultant @ resultant)/.2
    difference = u - .5*(resultant + u.mean(axis=0))
    derivative = jac - .5*jac.mean(axis=0)
    return (np.r_[z/sd, scale*difference.ravel()],
            np.vstack((peak/sd, scale*derivative.reshape(6, -1))))


def _joint(theta, chart, data, turning, prior, *, information=False, survey=None, taper=None):
    mu, jac = _total(chart, theta, turning, taper)
    weights = None if survey is None else survey.weights
    loss, grad, scatter_grad, weight = _bed_terms(mu, theta[-1], data, weights)
    centre, precision = prior
    offset = theta - centre
    n = 4 if turning else 3
    p = theta[:5*n].reshape(n, 5)
    heights = 1 + 5*np.arange(n)
    height2 = (np.exp(p[:, 1])/HEIGHT_SCALE_KM)**2
    central, derivative = _central_scales(p)
    delta = central - _LOG_CENTRAL_CM
    if survey is not None:
        residual, derivative_wind = _drift_penalty(theta, turning, survey.resultant)
    if information:
        # Conditional on scatter, the selected mode and the support decision.
        info = jac.T @ (weight[:, None]*jac) + precision[:-1, :-1]
        info[heights, heights] += 2*height2
        for i, row in enumerate(derivative):
            block = slice(5*i, 5*i+5)
            info[block, block] += np.outer(row, row)/_LOG_CENTRAL_SD**2
        if survey is not None:
            info += derivative_wind.T @ derivative_wind
        return info
    linear = precision @ offset
    value = loss + .5*(offset @ linear + height2.sum() + delta @ delta/_LOG_CENTRAL_SD**2)
    gradient = np.r_[grad @ jac, scatter_grad] + linear
    gradient[heights] += height2
    gradient[:5*n] += (delta[:, None]*derivative).ravel()/_LOG_CENTRAL_SD**2
    if survey is not None:
        value += .5 * residual @ residual
        gradient[:-1] += residual @ derivative_wind
    return value, gradient


def _starts(chart, data, support, centre, extent):
    r, xy = chart
    n = 4 if support is not None else 3
    for i, limits in enumerate(((1., 12.), (6., 60.), (20., 200.))):
        start = centre.copy()
        p = start[:5*n].reshape(n, 5)
        h = np.geomspace(*limits, n)
        p[:, 1:3] = np.log(np.column_stack((h, .4/h)))
        if support is not None:
            axis = np.array([np.sin(support.far).mean(), np.cos(support.far).mean()])
            length = max(30., np.percentile(r, 75))
            speed = (80., 160., 480.)[i]/length
            height = min(1000., length*(.4, .28, .26)[i])
            p[-1] = np.r_[np.log([(.2, .1, .1)[i], height, .25*speed]), axis*speed]
        elif i == 1:
            # One wind start from the angular first moment of training beds.
            axis = xy.T @ (r*np.exp(data.log_value-data.log_value.max())*(~data.censored))
            norm = np.linalg.norm(axis)
            if norm:
                p[-1, 3:] = axis/norm * min(.3, 30/extent)
        yield start


def _refit_vent(theta, chart, data, turning, prior, survey, taper, bounds):
    """Readjust log amplitude and height without rotating or losing a distal lobe."""
    active = np.flatnonzero(taper.strength)
    indices = (5*active[:, None] + [0, 1]).ravel()
    updated = theta.copy()

    def objective(x):
        updated[indices] = x
        loss, gradient = _joint(updated, chart, data, turning, prior, survey=survey, taper=taper)
        return loss, gradient[indices]

    result = minimize(objective, theta[indices], jac=True, method="L-BFGS-B",
                      bounds=[bounds[i] for i in indices],
                      options=dict(maxiter=300, maxls=40, ftol=1.e-11))
    if not result.success or not np.isfinite(result.fun):
        raise ArithmeticError("Vent-fed settling refit did not converge")
    updated[indices] = result.x
    return updated


def _fit(data, latitude, *, regularize_drift, taper_vent=False):
    from .wrapped_angular.reach import CrosswindSupport

    data = _training(data)
    domain = EarthDomain.wgs84(latitude)
    chart = _chart(data.xy, domain)
    survey = _survey(data.xy, domain) if regularize_drift else None
    support = CrosswindSupport.from_training(data, domain)
    turning = support is not None
    n = 4 if turning else 3
    prior = _prior(turning)
    extent = max(1., np.sqrt(np.mean(chart[0]**2)))
    units = np.ones(len(prior[0]))
    wind = 3 + 5*np.arange(n)
    units[wind] = units[wind+1] = 1/np.maximum(1., extent*np.geomspace(.08, .45, n))
    bounds = n*[(-30., 30.), np.log([.05, 2000.]), np.log([1.e-6, 5.]), (None, None), (None, None)]
    if turning:
        units[-2] = .05
        bounds.append((None, None))
    bounds.append(np.log([.08, 4.]))

    def objective(x):
        loss, gradient = _joint(x*units, chart, data, turning, prior, survey=survey)
        return loss, gradient*units

    fits = []
    for start in _starts(chart, data, support, prior[0], extent):
        result = minimize(objective, start/units, jac=True, method="L-BFGS-B", bounds=bounds,
                          options=dict(maxiter=2400, maxcor=30, maxls=40, ftol=1.e-10, gtol=1.e-6))
        if result.success and np.isfinite(result.fun):
            fits.append(result)
    if not fits:
        raise ArithmeticError("No converged joint settling fit")
    theta = min(fits, key=lambda result: result.fun).x*units

    def hits_bound(values):
        return any(abs(x-limit) < 1.e-6 for x, pair in zip(values, bounds, strict=True)
                   for limit in pair if limit is not None)

    at_bound = hits_bound(theta)
    taper = None
    if taper_vent and survey is not None:
        taper = _vent_taper(chart, theta, survey.resultant)
    if taper is not None:
        theta = _refit_vent(theta, chart, data, turning, prior, survey, taper, bounds)
        at_bound |= hits_bound(theta)
    info = _joint(theta, chart, data, turning, prior, information=True, survey=survey, taper=taper)
    return Populations(domain, theta, np.linalg.inv(info), len(fits), at_bound, turning, taper)


def fit_joint(data, latitude):
    """Previous joint control with independent winds (PR 288)."""
    return _fit(data, latitude, regularize_drift=False)


def fit(data, latitude):
    """Pooled wind control without the vent taper (PR 289)."""
    return _fit(data, latitude, regularize_drift=True)


def fit_tapered(data, latitude):
    """Joint settling with partially pooled winds and tapered broad vent terms."""
    return _fit(data, latitude, regularize_drift=True, taper_vent=True)


def _sparse_arc(xy, domain):
    """Widest open arc with at most 5% of the distinct non-vent sites."""
    from .wrapped_angular.reach import ANGLE_TOL, AngularReach, TURN

    if len(AngularReach.directions(xy, domain)) < 4:
        return None
    sites = np.unique(xy[np.any(xy != 0, axis=1)], axis=0)
    rays = np.sort(np.arctan2(*(sites * [1/domain.axis_scale, domain.axis_scale]).T))
    step = 1 + len(rays)//20
    widths = np.r_[rays[step:], rays[:step] + TURN] - rays
    span = widths.max()
    if span <= TURN/3 + ANGLE_TOL:
        return None
    # No preferred direction between tied gaps, even across the map seam.
    centres = rays[widths >= span - ANGLE_TOL] + span/2
    rear = np.array([np.sin(centres).mean(), np.cos(centres).mean()])
    return span, rear


def _share_thinning(pilot, data):
    arc = _sparse_arc(data.xy, pilot.domain)
    if arc is None:
        return pilot
    span, rear = arc
    survey = _survey(data.xy, pilot.domain)
    # Pool the same dimensionless winds as _drift_penalty. The optional
    # rotating transport term participates in the total but has no fixed axis.
    p = pilot.parameters[:15].reshape(3, 5)
    wind = p[:, 3:]
    k = np.hypot(np.exp(p[:, 2]), np.linalg.norm(wind, axis=1))
    drift = (wind/(k + np.exp(-p[:, 1]))[:, None]).mean(axis=0)
    speed = np.linalg.norm(drift)
    forward = drift + survey.resultant
    if speed < 1.e-10 or forward @ rear >= -1.e-10:
        return pilot
    axis = forward/np.linalg.norm(forward) - rear
    shape = _SharedThinning(axis/np.linalg.norm(axis), span, speed)
    chart = _chart(data.xy, pilot.domain)
    mu, _ = pilot._predict(chart)
    loss = shape.basis(chart, pilot.domain.rho_max)

    def terms(a):
        return _bed_terms(mu - a*loss, pilot.parameters[-1], data, survey.weights)

    # Optimize relative to the pooled speed so a nearly calm pilot has
    # little leverage. Fit the total with the same bed and censoring model.
    def objective(x):
        value, grad, _, _ = terms(speed*x[0])
        return value + 2*(x[0]-1)**2, 4*(x-1) - speed*(grad @ loss)

    fit = minimize(objective, [1.], jac=True, method="L-BFGS-B", bounds=[(0., 1.5/speed)],
                   options=dict(ftol=1.e-12, maxls=40))
    if not fit.success or not np.isfinite(fit.fun):
        raise ArithmeticError("Shared settling thinning did not converge")
    strength = speed*fit.x[0]
    if strength == 0:
        return pilot
    # Append conditional variance for the new coefficient. Treat pilot
    # direction, gap and prior scale as fixed, as for the vent taper.
    curvature = terms(strength)[3]
    covariance = np.pad(pilot.covariance, (0, 1))
    covariance[-1, -1] = 1/(4/speed**2 + curvature @ (loss**2))
    return replace(pilot, thinning=replace(shape, strength=strength), covariance=covariance,
                   at_bound=pilot.at_bound or strength >= 1.5 - 1.e-6)


def fit_shared(data, latitude):
    """Vent-tapered settling with one training-conditioned rear thinning rate."""
    return _share_thinning(fit_tapered(data, latitude), _training(data))
