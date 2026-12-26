"""A single-survey Steered Phase Shapes candidate. No phase or volume budget."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize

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
        raw = self.shapes[0].log_cm(xy)[:, None]
        offset, core, tail = self.coefficients.T
        shift, _ = phase_budget._transform(raw-self.pivot, np.exp(core), np.exp(tail))
        return self.pivot + offset + shift


def _shape(data, earth):
    # Minima enter the accepted survey at threshold. Keep the original flags
    # for the observation model and every held-out event.
    obs = replace(data, reported_minimum=None)
    if not footprints.supported(obs):
        return None
    shape, = footprints.infer(obs, earth)
    shape = phase_transport.fit(shape, data, core=True, backtrack=True)
    names = ("deposit",)
    pivot = np.array([np.median(data.log_value[~data.censored])])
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


def _inner(data, r, residual):
    """A positive, radially decreasing log lift for a resolved proximal excess."""
    keep = ~data.censored | data.interval
    xy, first, inverse, counts = np.unique(
        data.xy[keep], axis=0, return_index=True, return_inverse=True, return_counts=True)
    if len(xy) < 8:
        return 1., 0.
    radii = r[keep][first]
    fourth = np.partition(radii, 3)[3]
    scale = min(2.*fourth, .15*np.median(radii))
    if scale <= 0. or fourth > scale:
        return 1., 0.
    h = 1./(1.+(r[keep]/scale)**4)
    w = 1./counts[inverse.ravel()]
    score = (h*w) @ np.clip(residual[keep], -4., 4.)
    information = (h*w) @ h
    penalty = .5*np.log(2.)*np.sqrt(information)
    value = np.clip((score-penalty)/(.25+information), 0., np.log(32.))
    return scale, value


@dataclass(frozen=True)
class Survey:
    earth: EarthDomain
    model: Profile | None
    reference: survey_uncertainty.Reference
    scatter: float
    radius: float
    threshold: float
    scale: float
    lift: float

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
        core = self.lift/(1.+(r/self.scale)**4)
        # Ease only extreme log deficits below the survey floor. This
        # increasing transform is the identity at and above the floor.
        deficit = np.maximum(0., self.threshold-raw)
        gap = np.maximum(0., r-self.radius)
        relief = (.65*deficit**2/(1.+deficit))/(1.+(gap/(2.*self.radius))**2)
        # A smooth distal sensitivity assumption on the Earth domain.
        # It never clips a contour or rescales to a reference volume.
        outer = np.maximum(0., r-2.*self.radius)/1000.
        return raw + core + relief - np.log1p(outer**3)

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
    r = np.linalg.norm(x, axis=1)
    reference = survey_uncertainty.reference(data, x)
    model = _shape(data, earth)
    scale, lift = 1., 0.
    if model is not None:
        modelled = model.logs(data.xy)[:, 0]
        value = np.where(data.interval, .5*(data.log_value+data.interval_log_upper), data.log_value)
        scale, lift = _inner(data, r, value-modelled)
    threshold = min(np.log(.1), data.log_value[h].min())
    result = Survey(earth, model, reference, .6, r.max(), threshold, scale, lift)
    # Stabilize the residual bed variance in small surveys. Do not
    # estimate it from the gap between a threshold and a prediction.
    exact = ~data.censored & ~data.reported_minimum
    e = data.log_value[exact]-result.median(data.xy[exact])
    scatter = np.sqrt((np.minimum(4., e*e).sum()+6*.36)/(len(e)+6))
    return replace(result, scatter=.9*scatter)


def checks(field):
    """Numerical checks for prediction, separate from map eligibility."""
    z = field.reference
    scalars = [field.radius, field.scatter, field.scale, field.lift,
               field.threshold, z.length, z.intercept, z.pivot]
    return bool(np.isfinite(scalars).all() and field.scatter > 0 and field.scale > 0
                and np.isfinite(z.weights).all() and np.all(z.root.diagonal() > 0)
                and (field.sparse or np.isfinite(field.model.coefficients).all()))


def candidate():
    """For benchmark.evaluate without changing the publication registry."""
    return Model("steered-survey", "Steered Phase Shapes, single survey", fit, checks)
