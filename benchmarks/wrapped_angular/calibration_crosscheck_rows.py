"""A second implementation of the registered per-fit scores, independent of the scorer.

Parameter tuples are transcribed from DESIGN.md. No fitted survey, model routine,
or original thickness generator is needed by the functions in this module.
"""

from math import cos, fsum, log, pi, sin, sqrt

import numpy as np
from scipy.special import gammaincc, i0, logsumexp
from scipy.stats import gamma

PULSES = {
    "single": [(24, 2, 30, 0, 0, 6)],
    "fork": [(22, 2, 36, 0, 72, 10), (15, 2, 64, 0, -74, 9), (8, 2, 120, 0, 150, 1.3)],
    "secondary": [(11, 2, 19, 0, 0, 7), (10, 11, 22, 22, 0, 16)],
    "diffuse": [(25, 2, 28, 0, 0, 6), (25, 2, 1250, 52, 0, .8)],
}
SEEDS = (72437, 191411, 333667)
LEVELS = (.5, 1., 8., 32.)


def chart(latitude):
    """Integrate WGS84 surface areas numerically to recover the disk and east-axis scale."""
    a, f = 6378.137, 1./298.257223563
    e2 = f*(2.-f)
    nodes, weights = np.polynomial.legendre.leggauss(32)

    def area(s):
        u = .5*s*(1.+nodes)
        return .5*s*fsum(weights/(1.-e2*u*u)**2)

    polar = area(1.)
    radius = a*sqrt((1.-e2)*polar)
    phi = latitude*pi/180.
    sine = area(sin(phi))/polar
    east = a*cos(phi)/sqrt(1.-e2*sin(phi)**2)
    return 2.*radius, east/(radius*sqrt(1.-sine*sine))


RIM, AXIS = chart(47.)


def coordinates(xy):
    e = xy[:, 0]/AXIS
    n = xy[:, 1]*AXIS
    return e, n, np.hypot(e, n)


def truth(name, seed, xy):
    """Area thickness from normalized radial Gamma densities and directional projections."""
    east, north, radius = coordinates(xy)
    bearing = np.random.Generator(np.random.PCG64(seed)).uniform(-pi, pi)
    value = np.zeros(len(xy))
    for volume, power, length, offset, turn, strength in PULSES[name]:
        angle = bearing+(offset+turn*radius/(radius+50.))*pi/180.
        # Divide by the polar area Jacobian, using the analytic limit at the vent.
        density = gamma.pdf(radius, power, scale=length)/(1.-gammaincc(power, RIM/length))
        origin = (1./length**2 if power == 2 else 0.)/(1.-gammaincc(power, RIM/length))
        per_area = np.divide(density, radius, out=np.full_like(radius, origin), where=radius > 0.)
        rate = strength*(1.-(radius/RIM)**2)/(radius+15.)
        angular = np.exp(rate*(east*np.sin(angle)+north*np.cos(angle))) / (2.*pi*i0(rate*radius))
        value += 1.e5*volume*per_area*angular
    if not np.all(np.isfinite(value) & (value > 0.)):
        raise ArithmeticError("Unresolved independent analytic thickness")
    return value


def beyond(name, radius):
    def tail(volume, power, length, *_):
        far = gammaincc(power, RIM/length)
        return volume*(gammaincc(power, radius/length)-far)/(1.-far)

    return fsum(tail(*pulse) for pulse in PULSES[name])


def sample_quantile(ordered, probability):
    """Linear interpolation between one-dimensional order statistics."""
    where = (len(ordered)-1)*probability
    i = int(where)
    part = where-i
    if part == 0.:
        return float(ordered[i])
    return fsum([(1.-part)*ordered[i], part*ordered[i+1]])


def volume(name, values, record):
    total = sum(v for v, *_ in PULSES[name])
    ordered = np.sort(values, axis=None)
    low, middle, high, p99 = (sample_quantile(ordered, p) for p in (.025, .5, .975, .99))
    estimate = record["volumes_km3"][1]
    extra = record["beyond_survey_km3"]
    true_extra = beyond(name, record["max_radius_km"])
    signed = log(estimate)-log(total)
    a, z, b = log(low), log(total), log(high)
    # Two quantile losses, each multiplied by 40.
    lower_cost = z-a if z >= a else 39.*(a-z)
    upper_cost = b-z if z <= b else 39.*(z-b)
    return dict(
        truth_km3=total, map_km3=estimate, draw_q025=low, draw_q50=middle, draw_q975=high,
        covered=int(low <= total <= high), log_error=signed, abs_log_error=abs(signed), log_width=b-a,
        interval_score=lower_cost+upper_cost, draw_abs_log_error=abs(log(middle)-z),
        true_beyond_km3=true_extra, map_beyond_km3=extra, tail_error=(extra-true_extra)/total,
        draws=len(ordered), q99_km3=p99, max_km3=float(ordered[-1]),
        above_10000_km3=len(ordered)-int(np.searchsorted(ordered, 10000., side="right")),
        above_1000_medians=len(ordered)-int(np.searchsorted(ordered, 1000.*middle, side="right")),
    )


def spatial(log_cm, actual, weights):
    """Use disjoint weighted areas and the symmetric difference for intersection over union."""
    low, median, high = log_cm
    thick = actual >= .5
    target = np.log(actual)
    uncovered = (target < low) | (high < target)
    values = dict(
        coverage95=1.-fsum(weights[thick & uncovered])/fsum(weights[thick]),
        probe_truth_km3=fsum(weights*actual/1.e5),
        probe_map_km3=np.exp(logsumexp(np.log(weights)+median)-log(1.e5)),
    )
    for level in LEVELS:
        observed, predicted = actual >= level, median >= log(level)
        missing = fsum(weights[observed & ~predicted])
        extra = fsum(weights[predicted & ~observed])
        matched = fsum(weights[predicted & observed])
        values[f"iou_{level:g}"] = 1.-(missing+extra)/fsum([missing, extra, matched])
    return values


def forecast(name, seed, data, record, arrays, xy, weights):
    """A full row except for the mode and block identifiers, including both scrambles."""
    values = volume(name, arrays["draws"], record)
    field = np.split(truth(name, seed, xy), 2)
    predicted = np.split(arrays["log_cm"], 2, axis=1)
    left, right = [spatial(q, t, w) for q, t, w in zip(predicted, field, weights, strict=True)]
    for key, a in left.items():
        values[key] = .5*(a+right[key])
        values[key+"_spread"] = abs(a-right[key])
    fit = record["fit_checks"]
    fit_ok = int(fit["screen_retained"] >= .99998 and fit["max_ep_residual"] < 3.e-6
                 and fit["min_relative_ess"] >= .1 and fit["log_evidence_scramble_range"] < .1)
    map_ok = int(max(record["map_error"]) < .01)
    last = record["joint_volume"]["refinement"][-1]
    changes = last["sample_refinement"]
    split = last["split_relative_difference"]
    draw_ok = int(max(changes[0], changes[2]) < .12 and changes[1] < .06
                  and max(split[0], split[2]) < .15 and split[1] < .08
                  and last["maximum_field_quadrature_relative_difference"] < .01)
    return dict(**values, max_radius_km=coordinates(data.xy)[2].max(), sites=len(data.xy),
                upper=int(data.censored.sum()), minima=int(data.reported_minimum.sum()),
                effective_mode=record["mode"], survey_sha256=record["identity"]["survey_sha256"],
                fit_ok=fit_ok, map_ok=map_ok, draw_ok=draw_ok, passed=fit_ok*map_ok*draw_ok)
