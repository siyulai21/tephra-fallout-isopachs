"""Geometric and likelihood envelopes for two complete, unscreened conditional laws."""

from math import e, hypot, isfinite, log, log1p, pi, sqrt, tanh

import numpy as np

from src.empirical_isopach.models.wrapped_angular import geometry, regional
from . import calibration_continuation as original
from .calibration_receipts import require


EPSILON = 1.e-14
COEFFICIENTS = 126
MINIMUM = .045
RIM = 2.*6371.007180918
BANDS = tuple(3.*4**i for i in range(7))
LOCAL = (48., 12., 12.)
MODES = (geometry.CROSSWIND_POLAR, geometry.LOCAL_DIRECTION)


def check_constants():
    """Verify the dimensions and ranges entering the model-specific inequalities."""
    require(tuple(geometry.BANDS) == BANDS and tuple(geometry.REFERENCE_ORDERS) == (1, 2, 3)
            and geometry.SCALES == (3., 12., 48., 192.)
            and geometry.NOISES == (.3, .55, .9, 1.4), "Different basis or noise scales")
    require(regional.GEOMETRIES == ((1., 1.), (1., 2.), (2., 1.), (2., 2.))
            and regional.ARCHIVES == ((0., 1., .5), (.5, 3., 1./6), (.5, 30., 1./6), (.5, 300., 1./6)),
            "Different geometric or covariance labels")
    require(len(geometry.SHAPES) == 294 and all(reach >= 30. and 0. <= ecc <= .98
                                               for reach, ecc, _ in geometry.SHAPES),
            "Different transport constants")
    for power in (1., 2.):
        weights = geometry.heat_weights(power)
        require(weights.shape == (9,) and np.all(weights > 0.)
                and np.max(weights/weights[0]) <= sqrt(2.), "Different angular spectrum")
    require(1+len(BANDS)*17+2*len(LOCAL) == COEFFICIENTS, "Different padded dimension")


def continuation(row):
    return geometry.Continuation(row["mode"], row["inner_radius_km"],
                                 tuple(row["upwind_variance"]), row["support"])


def ratios(old, new):
    """Signed log prior changes at common positive labels. Check the original absolute maxima."""
    a, b = (np.asarray(t.upwind_variance) for t in (old, new))
    checks = original.prior(old, new)
    if checks["changed_prior_support"]:
        return dict(changed_support=checks["changed_prior_support"])
    low, high = np.minimum(a, b), np.maximum(a, b)
    ordinary = -np.sign(b-a)*np.log1p((high-low)/(1.+low))
    positive = low > 0.
    added = np.zeros_like(low)
    added[positive] = (np.sign(b-a)[positive]
                       * np.log1p((high-low)[positive]/(low[positive]*(1.+high[positive]))))
    index = geometry.BEARING_INDEX
    common = np.isfinite(old.log_shape_prior)
    values = np.r_[ordinary[index], added[index], added[index]][common]
    alternative = new.log_shape_prior[common]-old.log_shape_prior[common]
    require(np.isfinite(values).all() and np.max(np.abs(values)) == checks["max_common_log_change"],
            "Signed log ratios conflict with the absolute change calculation")
    np.testing.assert_allclose(values, alternative, rtol=1.e-12, atol=1.e-12)
    return dict(changed_support=0, log_prior_min=float(values.min()), log_prior_max=float(values.max()),
                log_ratio_check=float(np.max(np.abs(values-alternative))))


def extent(xy, axis, other):
    """Avoid cancellation between coordinates on nearly equal ellipses."""
    xy = np.asarray(xy)
    require(xy.ndim == 2 and xy.shape[1] == 2 and len(xy) and np.isfinite(xy).all()
            and 0. < axis < np.inf and 0. < other < np.inf, "Invalid projected chart")
    x, y = xy.T
    maximum = max(np.hypot(x/a, y*a).max() for a in (axis, other))
    factor = np.hypot(x/(axis*other), y).max()
    return dict(r_max=float(maximum), coordinate_factor=float(factor))


def field_constants(delta_radius, delta_support, delta_u):
    """At common physical coordinates. No division by the taper at the rim."""
    radial = sum((6.*delta_radius/l)**2 for l in BANDS)
    local = sum((delta_support/j)**2 for j in (1., 2., 3.))
    return dict(field_mean=147.*delta_u/4., field_basis=sqrt(radial+local))


def training_constants(n, r_max, delta, delta_radius, delta_support, delta_u):
    """One envelope for mean shifts, changes of basis and the relative covariance change."""
    require(n > 0 and 0. <= r_max < RIM and 0. <= delta < np.inf and 0. <= delta_radius < np.inf
            and 0. <= delta_support <= 1. and 0. <= delta_u <= 1., "Training chart outside the envelope")
    taper = r_max/(RIM**2*sqrt(1.-(r_max/RIM)**2))
    planar = (1.+r_max*taper)*delta
    direction = (planar+delta)/3.
    shape = (1.+5./3.)*delta+(5./3.)*planar
    cubic = delta_u/4.+delta/3.+3.*direction/8.
    linear = 2.*delta/3.+direction
    mean = shape+147.*(cubic+linear)
    sphere = hypot(planar, 2.*r_max*delta/RIM)
    eta = n*(2.*sqrt(3.)/(3.*e))*sphere
    radial = sum((2.*((5.*delta+3.*delta_radius)/l+(1.+sqrt(408.))*direction))**2 for l in BANDS)
    local = sum((delta_support/j+2.*direction+delta/length)**2 for j, length in enumerate(LOCAL, 1))
    return dict(rim_gradient=taper, planar_shift=planar, angular_shift=direction,
                sphere_shift=sphere, mean=mean, basis=sqrt(radial+local), eta=eta)


def bounds(n, bounded, log_floor, log_prior_min, log_prior_max, mean, basis, eta, field_mean, field_basis):
    """Evaluate the common-state variation and a distinct bound for continuous CDFs."""
    require(0 <= bounded <= n and n > 0 and -np.inf < log_floor <= 0.
            and -np.inf < log_prior_min <= log_prior_max < np.inf
            and all(0. <= v < np.inf for v in (mean, basis, eta, field_mean, field_basis)),
            "Invalid perturbation or evidence")
    radius2 = 4.*(-log_floor+.5*(COEFFICIENTS+bounded)*log(2.)-log(EPSILON))
    radius = sqrt(radius2)
    shift = sqrt(n/MINIMUM)*(mean+basis*radius)
    width = log_prior_max-log_prior_min
    covariance = n*log1p(eta)+eta*radius2
    location = 2.*sqrt(1.+eta)*radius*shift+shift**2
    limit = .5*(width+covariance+location)
    zero = not (limit or field_mean or field_basis)
    cost = 0. if zero else EPSILON
    movement = field_mean+radius*field_basis
    slope = sqrt((1./16.+n/MINIMUM)/(2.*pi))
    variation = cost+(1.-cost)*tanh(.5*limit)
    require(isfinite(limit) and isfinite(movement), "Overflow in geometry comparison")
    return dict(norm_radius=radius, mahalanobis=shift, log_prior_span=width, covariance_term=covariance,
                mean_term=location, log_half_span=limit, state_tv=variation, max_change_good=movement,
                bad_probability=cost, density_upper=slope, cdf_margin=slope*movement,
                cdf_upper=min(1., variation+cost+slope*movement))


def evidence(box):
    return original.evidence(box["diagonal"], box["residual"], box["width"])


def compare(record, supplement):
    """Preserve the earlier inclusion status, including unmatched geometries."""
    left, right = record["saved"], record["recomputed"]
    previous = original.compare(record)
    base = dict(survey=record["survey"], effective=left["mode"], previous=previous["status"],
                previous_state_tv=previous.get("state_tv"), previous_cdf_upper=previous.get("cdf_upper"))
    if left["mode"] != right["mode"] or left["mode"] not in MODES:
        return dict(**base, status="different-mode")
    logs = ratios(continuation(left), continuation(right))
    if logs["changed_support"]:
        return dict(**base, **logs, status="different-support")
    a, b = (evidence(box) for box in (supplement["saved_box"], record["box"]))
    require(a["sites"] == b["sites"] and a["exact"] == b["exact"] and a["log_box"] == b["log_box"],
            "Different event or exact observations")
    n = a["sites"]
    def difference(key):
        return abs(left[key]-right[key])

    delta_u = max(abs(u-v) for u, v in zip(left["upwind_variance"], right["upwind_variance"], strict=True))
    radius, strength = difference("inner_radius_km"), difference("support")
    axis = difference("axis")
    delta = axis*supplement["coordinate_factor"]
    extent_km = supplement["r_max"]
    if extent_km >= RIM:
        return dict(**base, status="outside-rim")
    field = field_constants(radius, strength, delta_u)
    data = training_constants(n, extent_km, delta, radius, strength, delta_u)
    limit = bounds(n, n-a["exact"], min(a["log_floor"], b["log_floor"]), logs["log_prior_min"],
                   logs["log_prior_max"], data["mean"], data["basis"], data["eta"], **field)
    return dict(**base, status="complete", rows=n, bounded=n-a["exact"], r_max=extent_km,
                log_evidence_saved=a["log_floor"], log_evidence_recomputed=b["log_floor"],
                delta_radius=radius, delta_support=strength, delta_u=delta_u, delta_axis=axis,
                max_shift_km=delta, **logs, **field, **data, **limit)
