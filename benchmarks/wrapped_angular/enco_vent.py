"""Local derivative classification and finite contrasts in the regional log field.

The gradient and Hessian here are in physical disk coordinates (east, north),
before scaling into the projected ellipse. No source-area model or bed noise
is included. See comparisons/wrapped-angular-covariance/enco-vent/design.md.
"""

from itertools import combinations

import numpy as np
from scipy.special import ndtr

from src.empirical_isopach.models.wrapped_angular import geometry as geo
from .enco_radial_prior import spectrum


DISTANCES = np.array([0., .1, 1., 3., 10.])
BEARINGS = np.arange(16)*np.pi/8.
RAYS = np.column_stack((np.sin(BEARINGS), np.cos(BEARINGS)))
INNER, OUTER = np.asarray(list(combinations(range(len(DISTANCES)), 2))).T
FACTORS = np.array([1., 2., 10.])
REACH, ECCENTRICITY, AZIMUTH = np.tile(geo.SHAPES, (3, 1)).T
ALPHA = 1./(REACH*(1.-ECCENTRICITY))
EXTRA = np.arange(len(ALPHA)) >= len(geo.SHAPES)
TOL = 1.e-8
TOL_DERIVATIVE = 1.e-5


def discrepancy(a, b, tolerance=TOL):
    value = float(np.max(np.abs(np.asarray(a)-b)))
    if not np.isfinite(value) or value > tolerance:
        raise ArithmeticError(f"Absolute discrepancy {value:.12g} exceeds tolerance {tolerance:.12g}")
    return value


def prior_weights(law):
    """Construct the 882 probabilities from the physical parameters directly."""
    if law.mode not in geo.POLAR:
        raise ValueError("A polar law is required")
    base = np.asarray(geo.SHAPES)
    count = len(np.unique(base[:, 0]))*len(np.unique(base[:, 1]))
    directional = np.where(base[:, 1] > 0., 1./len(BEARINGS), 1.)
    index = np.rint(base[:, 2]*len(BEARINGS)/(2.*np.pi)).astype(int)
    u = np.asarray(law.upwind_variance)[index]
    ordinary = directional/(count*(1.+u))
    result = np.concatenate((ordinary, ordinary*u*.5, ordinary*u*.5))
    discrepancy(result, np.exp(law.log_shape_prior), 1.e-15)
    discrepancy(result.sum(), 1., 1.e-14)
    return result


def dipole(scale, law):
    """Coefficient on the random local slope. The stored pair is north, east."""
    return law.support*(1./3.-1./scale)


def gradient(scale, law, shape, beta):
    """Gradient at specified coefficients, using the stored harmonic order."""
    drift = np.zeros((len(shape), 2))
    if law.mode != geo.TAPERED_ADVECTION:
        a = AZIMUTH[shape]
        drift = (ALPHA[shape]*ECCENTRICITY[shape])[:, None]*np.column_stack((np.sin(a), np.cos(a)))
    if law.support:
        drift += dipole(scale, law)*beta[:, [121, 120]]
    return drift


def curvature(design, law):
    """Constant and radial coefficient loadings for the isotropic Hessian.

    Only applicable when the local harmonics vanish identically. The deterministic
    slope from the mean can be nonzero without affecting the Hessian formula.
    """
    scale, amplitude, power = design
    if dipole(scale, law):
        raise ValueError("Active random gradient also permits an anisotropic Hessian")
    h = ECCENTRICITY/(1.-ECCENTRICITY)
    u = np.asarray(law.upwind_variance)[np.tile(geo.BEARING_INDEX, 3)]
    mean = (-3./scale**2-ALPHA**2/(1.+ALPHA*scale)
            -3.*h*(u/8.+EXTRA)/scale**2)
    d2 = (3.*4.**np.arange(7))**2
    inner = law.inner_radius_km**2
    z = inner/(inner+d2)
    derivative = d2*(1.+2.*z)/(inner+d2)**2
    zero, first = spectrum(power)[:2]
    weights = (2.*amplitude/np.sqrt(3.))*(derivative+(1.-first/zero)*z**3/(2.*scale**2))
    return mean, weights


def still_air(scale, reach, support):
    """Quadratic coefficients of log median ratio and log mean of the ratio."""
    log_median = -.5*(3./scale**2+1./(reach*(reach+scale)))
    return log_median, log_median+.5*(support*(1./3.-1./scale))**2


def strict(mu, variance, cutoff):
    """Probability a Gaussian is strictly above a cutoff, including point masses."""
    if (not np.isfinite(np.asarray(mu)).all() or not np.isfinite(np.asarray(cutoff)).all()
            or not np.isfinite(np.asarray(variance)).all() or np.any(np.asarray(variance) < 0.)):
        raise ValueError("Finite mean and cutoff with nonnegative finite variance required")
    x = np.asarray(mu)-cutoff
    sd = np.sqrt(variance)
    if np.all(sd > 0.):
        return ndtr(x/sd)
    return np.where(sd > 0., ndtr(x/np.where(sd > 0., sd, 1.)), x > 0.)


def classes(design, law, shape, beta, covariance):
    """Component probabilities of a nonzero gradient, strict maximum and minimum.

    The full covariance must already have passed a positive-definiteness check.
    beta=None and covariance=None denote independent standard normal coefficients.
    """
    shape = np.asarray(shape)
    result = np.zeros((len(shape), 3))
    if dipole(design[0], law):
        # A nonsingular Gaussian dipole has zero mass at any fixed point.
        result[:, 0] = 1.
        return result
    base, w = curvature(design, law)
    active = (ECCENTRICITY[shape] == 0.) | (law.mode == geo.TAPERED_ADVECTION)
    result[~active, 0] = 1.
    if active.any():
        mu = base[shape[active]]
        var = w@w
        if beta is not None:
            mu = mu+beta[active, 1:8]@w
            var = w@covariance[1:8, 1:8]@w
        if not np.isfinite(var) or var <= 0.:
            raise ArithmeticError("A strictly positive variance of radial curvature is required")
        # Keep both tails even when one is tiny.
        result[active, 1] = ndtr(-mu/np.sqrt(var))
        result[active, 2] = ndtr(mu/np.sqrt(var))
    discrepancy(result.sum(axis=1), 1.)
    return result


def contrast_points(domain):
    """16 physical bearings at each of five authalic arcs, in production coordinates."""
    r = domain.rho_max*np.sin(DISTANCES/domain.rho_max)
    xy = (r[:, None, None]*RAYS[None, :, :]).reshape(-1, 2)
    xy *= np.array([domain.axis_scale, 1./domain.axis_scale])
    discrepancy(domain.arc_km(domain.rho(xy)), np.repeat(DISTANCES, len(RAYS)), 1.e-12)
    return xy


def differences(values):
    """Turn one row per point (distance-major) into one per contrast and ray."""
    v = values.reshape(len(DISTANCES), len(RAYS), -1)
    return (v[OUTER]-v[INNER]).reshape(len(OUTER)*len(RAYS), -1)


def contrast_variance(w, dw, covariance):
    """Contrast variance by differences. Check an independent covariance identity."""
    left = dw if covariance is None else dw@covariance
    direct = np.einsum("ij,ij->i", left, dw)
    if np.any(direct < 0.):
        raise ArithmeticError("Negative contrast variance")
    gram = (w if covariance is None else w@covariance)@w.T
    points = np.arange(len(w)).reshape(len(DISTANCES), len(RAYS))
    i, j = points[INNER].ravel(), points[OUTER].ravel()
    subtractive = gram[i, i]+gram[j, j]-gram[i, j]-gram[j, i]
    return direct, discrepancy(direct, subtractive)


def fold_rays(probabilities, weights):
    """Marginals and union bounds. The last dimension labels the shared rays."""
    p = np.asarray(probabilities)
    weights = np.asarray(weights)
    if (p.ndim < 2 or weights.shape != (len(p),) or not np.isfinite(weights).all()
            or np.any(weights < 0.) or not np.isfinite(p).all() or np.any((p < 0.) | (p > 1.))):
        raise ValueError("Invalid ray probabilities or weights")
    lower = np.max(p, axis=-1)
    upper = np.minimum(1., p.sum(axis=-1))
    rays = np.tensordot(weights, p, axes=1)
    lo = np.tensordot(weights, lower, axes=1)
    hi = np.tensordot(weights, upper, axes=1)
    return np.concatenate((rays, rays.mean(axis=-1, keepdims=True), lo[..., None], hi[..., None]), axis=-1)


def finite(transport, w, dw, shape, weights, beta=None, covariance=None):
    """All 10 pairs by 3 thresholds, integrated within one coefficient group."""
    if (beta is None) != (covariance is None):
        raise ValueError("Supply both posterior parameters or neither")
    variance, error = contrast_variance(w, dw, covariance)
    mean = transport[shape]
    if beta is not None:
        mean = mean+beta@dw.T
    result = []
    for f in FACTORS:
        p = strict(mean, variance, np.log(f)).reshape(len(mean), len(OUTER), len(RAYS))
        result.append(fold_rays(p, weights))
    result = np.stack(result, axis=1)
    if (np.any(result[:, :, -3] > result[:, :, -2]+TOL)
            or np.any(result[:, :, -2] > result[:, :, -1]+TOL)
            or np.any(np.diff(result, axis=1) > TOL)):
        raise ArithmeticError("Union bounds or monotonicity error")
    return result, error
