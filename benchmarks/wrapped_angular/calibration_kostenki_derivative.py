"""A physical-chart displacement bound for the archived exterior wrapped basis."""

from fractions import Fraction
from itertools import product
from math import cos, radians, sin, sqrt

import numpy as np

from src.empirical_isopach.models.wrapped_angular import geometry as geo
from . import calibration_borshchevo_geometry as disk
from .calibration_receipts import require

DIAMETER = disk.DIAMETER
D = disk.DISTANCE
STEP = .001
BANDS = (3., 12., 48., 192., 768., 3072., 12288.)


def scalar_checks():
    """Verify the constants above estimated derivative norms without rounding inequalities."""
    f = Fraction
    eta, speed = f(13, 10), f(32, 1000)
    first = f(2224**2, 2224**2+192**2)
    radial = f(1141, 1000)
    require(first > f(99, 100) and max(1-first, f(2228**2, 12742**2-2228**2)) < speed,
            "Taper rate or radial step")
    require(radial**2 > eta and (f(1, 2)+speed*radial)**2+speed**2*eta < f(29, 100)
            and 7*f(29, 100) < eta*4*first**2 and eta*f(24, 10)/3 == f(104, 100),
            "Invalid combined derivative constant")
    require(geo.SCALES == (3., 12., 48., 192.) and tuple(geo.BANDS) == BANDS
            and DIAMETER > 12742. and D == 1.10, "Wrong geometry")
    rows = []
    for p in (1, 2):
        weights = [f(1), *(f(1, m**(2*p)) for m in range(1, 4))]
        total = sum(weights)
        moment = sum(x*m*m for m, x in enumerate(weights))/total
        require(total <= f(85, 36) < f(24, 10) and moment < eta, "Reference angular spectrum")
        heat = geo.heat_weights(float(p))**2
        require(heat.shape == (9,) and np.all(heat > 0.), "Unsupported heat weights")
        value = float(heat@np.arange(9)**2/heat.sum())
        require(value < 1.3, "Unsupported heat curvature")
        rows.append(dict(power=p, reference_variance=str(total), reference_moment=str(moment),
                         heat_moment=value))
    return rows


def geometry_check(radius, continuation):
    require(2224. < radius-D < radius+D < 2228. and radius-D > continuation.inner_radius_km
            and continuation.mode == "crosswind-polar" and getattr(continuation, "support", 0.) == 0.,
            "Bound outside the registered exterior domain")


def limit(radius, amplitude):
    """Matrix operator norm integrated over at most 1.1 km in the scaled Lambert chart."""
    require(2224. < radius-D < radius+D < 2228. and np.all(np.isin(amplitude, [1., 2.])),
            "Unsupported scale or chart radius")
    g = 1./(1.+(np.asarray(BANDS)/(radius+D))**2)
    return amplitude*D/(radius-D)*sqrt(1.04*(g@g))


def derivatives(radius, angle, scale, amplitude, power):
    """Explicit directional derivatives, ordered as in the historical 120-column basis."""
    m = np.arange(9)
    taper = radius*sqrt(1.-(radius/DIAMETER)**2)/np.hypot(radius, scale)
    zeta = scale**2/(radius**2+scale**2)-radius**2/(DIAMETER**2-radius**2)
    ref = np.r_[1., taper**np.arange(1, 4)/np.arange(1, 4)**power]
    heat = geo.heat_weights(power)*taper**m
    source = np.sum(np.arange(4)*ref**2)/(ref@ref)
    weighted = np.sum(m*heat**2)/(heat@heat)
    normalized = heat*sqrt((ref@ref)/(heat@heat))
    steps = radius**2/(radius**2+np.asarray(BANDS)**2)
    common = (amplitude/sqrt(3.)/radius)*normalized[:, None]*steps[None, :]
    radial = common*(2.*(1.-steps[None, :])+zeta*(source-weighted+m[:, None]))
    transverse = m[:, None]*common
    parts = [np.zeros((2, 1)), np.vstack((radial[0], transverse[0]))]
    for j in range(1, 9):
        phase = j*angle
        parts.append(np.vstack((cos(phase)*radial[j], -sin(phase)*transverse[j])))
        parts.append(np.vstack((sin(phase)*radial[j], cos(phase)*transverse[j])))
    return np.hstack(parts)


def validate(radius, axis, continuation):
    geometry_check(radius, continuation)
    require(axis > 0., "Invalid physical chart")
    for s, a, p in product(geo.SCALES, (1., 2.), (1., 2.)):
        for r, az in product((radius-D, radius, radius+D), range(0, 360, 45)):
            angle = radians(az)
            directions = np.array([[sin(angle), cos(angle)], [cos(angle), -sin(angle)]])
            site = r*directions[0]
            offsets = STEP*np.vstack((directions, -directions))
            xy = (site+offsets)*[axis, 1./axis]
            observed = geo.basis(xy, axis, s, a, p, "wrapped", continuation)
            finite = (observed[:2]-observed[2:])/(2.*STEP)
            x = derivatives(r, angle, s, a, p)
            norms = np.linalg.norm(x, axis=1)
            require(x.shape == (2, 120) and np.all(norms > 0.), "Unexpected derivative columns")
            err = np.linalg.norm(x-finite, axis=1)
            cosine = float(x[0]@x[1]/np.prod(norms))
            estimate = float(np.linalg.svd(x, compute_uv=False)[0])
            bound = limit(radius, a)/D
            require(max(err) < 1.e-8 and abs(cosine) <= 1.e-12 and estimate <= bound+1.e-10,
                    "Derivative check failed")
            yield dict(scale=s, amplitude=a, power=p, radius_km=r, bearing_deg=az, radial_norm=norms[0],
                       transverse_norm=norms[1], norm=estimate, upper=bound, cosine=cosine,
                       radial_error=err[0], transverse_error=err[1])


def improve(radius, vectors, law, previous):
    amplitude = vectors["amplitude"]
    require(np.all(np.isin(vectors["power"], (1., 2.))) and np.all(np.isin(vectors["scale"], geo.SCALES)),
            "Unsupported basis setting")
    step = limit(radius, amplitude)
    require(np.all(step <= disk.basis_change(radius)+1.e-9), "Larger basis bound")
    # Keep the training covariance, chordal metric, and every local term unchanged.
    f = vectors["fraction"]*vectors["noise"]**2
    scaled = sqrt(3.)*disk.separation(radius)/vectors["length"]
    loss = -np.expm1(np.log1p(scaled)-scaled)
    mean = (disk.transport_change(radius, vectors["scale"], vectors["shape"])+step*vectors["beta_norm"]
            +f*vectors["distance_alpha"][:, 3])
    variance = step**2+2.*f*loss
    e = (step*vectors["basis_residual"]+f*vectors["distance_lambda"][:, 3])/law.sd
    delta = np.sqrt(variance)
    limits = dict(D=mean, d2=variance, L=np.minimum(delta, e+f*loss/law.sd), H=np.minimum(delta, e))
    require(np.all(law.sd > delta) and np.all(limits["L"] >= limits["H"]),
            "Invalid conditional slopes")
    for name, x in limits.items():
        require(np.all((0. <= x) & (x <= previous[name]+1.e-9)), "Spatial limits not nested")
    return step, limits
