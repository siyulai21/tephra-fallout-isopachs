"""A single-survey Steered Phase Shapes candidate. No phase or volume budget."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import isotonic_regression, minimize
from scipy.special import logsumexp

from ..core.distributions import Marginals
from ..core.earth import EarthDomain
from . import Model, footprints, phase_budget, phase_flanks, phase_transport, survey_uncertainty


@dataclass(frozen=True)
class Profile:
    """One calibrated log profile without the joint solver’s volume constraint."""

    shapes: tuple[footprints.Shape]
    pivot: np.ndarray
    coefficients: np.ndarray

    def logs(self, xy):
        return self.calibrate(self.shapes[0].log_cm(xy)[:, None])

    def calibrate(self, raw):
        offset, core, tail = self.coefficients.T
        shift, _ = phase_budget._transform(raw-self.pivot, np.exp(core), np.exp(tail))
        return self.pivot + offset + shift


def _shape(data, earth, *, ring_support=False):
    # Preserve the exposure operator through all primary shape fits. Only
    # the signed source survey replays the historical point convention.
    obs = data if isinstance(data, footprints.FieldEvidence) else replace(data, reported_minimum=None)
    if not footprints.supported(obs):
        return None
    shape, = footprints.infer(obs, earth, ring_support=ring_support)
    shape = phase_transport.fit(shape, data, core=True, backtrack=True)
    names = ("deposit",)
    levels = data.log_value[~data.censored]
    if not len(levels):
        # This is a numerical centring constant. Score both endpoints below.
        levels = .5*(data.log_value + data.interval_log_upper)[data.interval]
    pivot = np.array([np.median(levels)])
    term = phase_budget._term(data, [(names,)]*len(data.xy), names, [shape], pivot, whole=False)
    variance = np.square([.35, .18, .23])

    def objective(v):
        offset, core, tail = v.reshape(3, 1)
        loss, grad = term(offset, np.exp(core), np.exp(tail))
        return loss + .5*v @ (v/variance), grad.ravel()+v/variance

    fit = minimize(objective, np.zeros(3), jac=True, method="L-BFGS-B",
                   bounds=[(-1., 1.), (-.35, .35), (-.45, .5)],
                   options={"ftol": 1.e-11, "maxiter": 500})
    if not fit.success or not np.isfinite(fit.fun):
        raise ArithmeticError("Single-survey amplitude fit failed")
    shape = replace(shape, guard=phase_flanks.learn(data, earth))
    return Profile((shape,), pivot, fit.x[None, :])


# The same octave lattice for every survey, from about a metre to Earth.
# The basis at zero is defined by continuity.
def _basis(r, knots):
    return 1./(1.+(r[:, None]/knots)**4)


@dataclass(frozen=True)
class Thinning:
    """One monotone log-radius function and one positive log contrast."""

    knots: np.ndarray
    centre: np.ndarray
    weight: np.ndarray
    contrast: float

    def apply(self, raw, pivot, r):
        result = pivot + self.contrast*(raw-pivot)
        for start in range(0, len(r), 8192):
            s = slice(start, start+8192)
            result[s] += (_basis(r[s], self.knots)-self.centre) @ self.weight
        return result


def _shelf_correction(field, background, radii):
    """Limit cancellation of radial decline on the positive log-spaced rings."""
    # A nonincreasing residual preserves half the background log drop.
    # Squared radius gives relative annular area on a log-radius grid.
    residual = field - .5*background
    weights = radii**2
    fit = np.column_stack([isotonic_regression(ray, weights=weights, increasing=False).x
                           for ray in residual.T])
    # Regularize the displacement alone over one steering slope interval
    # (5 degrees) and the corresponding local distance in log radius.
    sigma = np.pi/36
    widths = sigma/np.log(radii[1]/radii[0]), sigma*field.shape[1]/(2*np.pi)
    return gaussian_filter(fit-residual, widths, mode=("constant", "wrap"))


def limit_shelves(profile, thinning, xy, radii, z):
    """Recheck the calibrated native field for sharp turns between steering probes."""
    shape, = profile.shapes
    if shape.transport is None:
        return z
    field = z[1:].reshape(len(radii)-1, -1)

    def bend(values):
        logs = np.vstack([np.full(field.shape[1], z[0]), values])
        return phase_transport._worst_indent(logs, radii, fine=True)

    original = bend(field)
    if original < 45.:
        return z
    # Hold calibration, flank support and attenuation fixed. Remove the
    # directional gain and any local core adjustment from the reference.
    background = replace(shape, transport=None, core=None).log_cm(xy)
    background -= shape.transport.attenuation(footprints._chart(xy, shape.earth))
    raw = profile.calibrate(background[:, None])[:, 0]
    reference = thinning.apply(raw, profile.pivot[0], shape.earth.rho(xy))
    trial = field + _shelf_correction(field, reference[1:].reshape(field.shape), radii[1:])
    if trial.max() > z[0]+1.e-8 or bend(trial) >= original:
        return z
    return np.r_[z[0], trial.ravel()]


def _thinning(data, earth, profile):
    """Fit one order-preserving correction, identifiable at the median radius."""
    xy, inverse, counts = np.unique(data.xy, axis=0, return_inverse=True, return_counts=True)
    weight = 1./counts[inverse.ravel()]
    knots = earth.rho_max * np.exp2(np.arange(-24, 1))
    centre = _basis(np.array([np.median(earth.rho(xy))]), knots)[0]

    def design(points):
        log_cm = profile.logs(points)[:, 0]
        radial = _basis(earth.rho(points), knots)-centre
        return log_cm, np.column_stack([log_cm-profile.pivot[0], radial])

    baseline, matrix = design(data.xy)
    # Midpoints in log radius with exact annular areas. Only the gradient
    # of log mass is needed, so common area and unit factors cancel.
    edges = np.geomspace(knots[0], earth.rho_max, 97)
    radii = np.r_[knots[0]/np.sqrt(2.), np.sqrt(edges[1:]*edges[:-1])]
    areas = np.diff(np.r_[0., edges**2])
    theta = np.arange(144)*(2.*np.pi/144)
    q = earth.axis_scale
    rays = np.c_[q*np.sin(theta), np.cos(theta)/q]
    remote, nodes = design((radii[:, None, None]*rays).reshape(-1, 2))
    remote += np.repeat(np.log(areas), len(theta))
    # Regularize contrast around unity and the log loss per octave around
    # zero. The weak log-mass term expresses parsimony without a volume target.
    scale = np.r_[.2, np.ones(len(knots))]

    def objective(v):
        change = scale*v
        losses, scores = footprints.event(data, baseline+matrix @ change)
        mass = remote+nodes @ change
        total = logsumexp(mass)
        loss = weight @ losses + .5*(v @ v) + .25*total
        grad = (weight*scores) @ matrix + .25*(np.exp(mass-total) @ nodes)
        return loss, scale*grad+v

    result = minimize(objective, np.zeros(len(scale)), jac=True, method="L-BFGS-B",
                      bounds=[(-4., None)]+[(0., None)]*len(knots),
                      options={"ftol": 1.e-11, "maxiter": 500})
    if not result.success or not np.isfinite(result.fun):
        raise ArithmeticError("Survey thinning fit failed")
    return Thinning(knots, centre, result.x[1:], 1.+scale[0]*result.x[0])


@dataclass(frozen=True)
class Survey:
    earth: EarthDomain
    model: Profile | None
    reference: survey_uncertainty.Reference
    scatter: float
    thinning: Thinning | None

    @property
    def sparse(self):
        """A radial prediction for validation only. Never publish it as a plume."""
        return self.model is None

    def median(self, xy):
        """Evaluate the single field on source-centred equal-area coordinates in km."""
        r = self.earth.rho(xy)
        if self.model is None:
            z = self.reference
            return z.intercept - 1.35*(np.log(r+z.length)-z.pivot)
        raw = self.model.logs(xy)[:, 0]
        return self.thinning.apply(raw, self.model.pivot[0], r)

    def distribution(self, xy, noise=False, log_sd=0.):
        z = self.median(xy)
        x = footprints._chart(xy, self.earth)
        m, var = self.reference.predict(x)
        # Second moment about the SPS prediction. Bound the reference's
        # leverage when extrapolating far beyond the survey.
        latent = np.minimum(25., .9*(var + (m-z)**2))
        if self.model is None:
            latent += 1.
        if noise:
            latent += self.scatter**2 + np.square(log_sd)
        return Marginals(np.ones(1), z[None, :], latent[None, :])

    def quartiles(self, xy):
        return self.distribution(xy).quantiles([.25, .5, .75])


def fit(data, latitude):
    """Fit accepted training observations alone, with minimum flags retained.

    Check Survey.sparse before making a map. The distribution describes
    marginal predictions, not coherent draws for an integrated volume.
    """
    data = data.canonical()
    if np.any(data.lower_censored & ~data.interval):
        raise ValueError("Use the survey fitting table with reported minima at threshold")
    h = ~data.censored | data.interval
    if not h.any():
        raise ValueError("The survey needs a positive thickness or range")
    earth = EarthDomain.wgs84(latitude)
    x = footprints._chart(data.xy, earth)
    reference = survey_uncertainty.reference(data, x)
    # Retain the signed source-survey replay. Primary section fits use survey_template.
    model = _shape(data, earth)
    thinning = None if model is None else _thinning(data, earth, model)
    result = Survey(earth, model, reference, .6, thinning)
    # Stabilize the residual bed variance in small surveys. Do not
    # estimate it from the gap between a threshold and a prediction.
    exact = ~data.censored & ~data.reported_minimum
    e = data.log_value[exact]-result.median(data.xy[exact])
    scatter = np.sqrt((np.minimum(4., e*e).sum()+6*.36)/(len(e)+6))
    return replace(result, scatter=.9*scatter)


def checks(field):
    """Numerical checks for prediction, separate from map eligibility."""
    z = field.reference
    scalars = [field.scatter, z.length, z.intercept, z.pivot]
    t = field.thinning
    valid = (t is None if field.sparse else
             t is not None and np.isfinite(field.model.coefficients).all()
             and np.isfinite(t.weight).all() and np.all(t.weight >= 0.)
             and np.isfinite(t.contrast) and t.contrast > 0.)
    return bool(valid and np.isfinite(scalars).all() and field.scatter > 0
                and np.isfinite(z.weights).all() and np.all(z.root.diagonal() > 0))


def candidate():
    """For benchmark.evaluate without changing the publication registry."""
    return Model("steered-survey", "Steered Phase Shapes, single survey", fit, checks)
