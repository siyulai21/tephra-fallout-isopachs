"""Distance-dependent steering of a phase's own smooth footprint.

The data determine a circular coordinate system, never a prescribed wind.
Fit a low-order periodic change in log cm. The same operators also work
when only the sum with a frozen background has been measured.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from . import footprints, phase_core, phase_flanks
from .wrapped_angular.parsimonious import RegionalFlanks


@dataclass(frozen=True)
class Transport:
    centre: float
    zoom: float
    scale: float
    reach: float
    strength: float
    regional: RegionalFlanks
    tail_weight: float = 0.
    coefficients: np.ndarray | None = None

    def summary(self):
        return dict(bearing_deg=float(np.degrees(self.centre) % 360.), angular_zoom=self.zoom,
                    scale_km=self.scale, reach_km=self.reach, strength=self.strength, tail_weight=self.tail_weight,
                    bands=self.regional.summary(), coefficients=self.coefficients.tolist())

    def factors(self, x):
        """Radial windows and angular harmonics. No bins, seams or fixed axis."""
        r = np.linalg.norm(x, axis=1)
        angle = np.arctan2(*x.T) - self.centre
        # Map the circle onto itself. Resolve a narrow forward fan more
        # finely without spending the same degrees of freedom behind it.
        theta = 2.*np.arctan2(self.zoom*np.sin(.5*angle), np.cos(.5*angle))
        narrow = (self.zoom-1.)/4.5
        u = np.log(r/self.scale + .32) - .5*np.log1p((r/(1.1*self.reach))**2)
        knots = np.linspace(-2., 3., 24)
        width = .8 - .62*narrow*expit(6.*(knots+.24))
        radial = np.exp(-.5*((u[:, None]-knots)/width)**2) * np.sqrt(.4/width)
        # Suppress angular variation at the vent. Keep a common intercept.
        weight = r/(r+.3*self.scale)
        angular = np.column_stack([np.full(len(x), .55), weight*np.cos(theta), weight*np.sin(theta),
                                   .5*weight*np.cos(2*theta), .5*weight*np.sin(2*theta),
                                   .1*weight*np.cos(3*theta), .1*weight*np.sin(3*theta)])
        front = 1. - r/(r+.065*self.scale)*.5*(1.-np.cos(angle))
        gain = self.strength*(.5+.9*narrow)
        # Fine radial windows in a narrow plume are for sustained transport.
        # Do not let those windows corrugate the inner flank.
        broad = 1. - narrow/(1.+(r/(.66*self.scale))**2)
        return radial, angular * (front*gain*broad)[:, None]

    def design(self, x):
        a, b = self.factors(x)
        return (a[:, :, None]*b[:, None, :]).reshape(len(x), -1)

    def attenuation(self, x):
        """Taper the continuation and suppress unsupported spread on sampled fans."""
        theta, r = np.arctan2(*x.T), np.linalg.norm(x, axis=1)
        cost = np.zeros(len(x))
        for band in self.regional.bands:
            delta = np.cos(theta-band.centre) - np.cos(band.half)
            inside = np.maximum(0., delta)/max(.8, np.sin(band.half))
            edge = -np.expm1(-2.*inside**2)
            side = -np.expm1(4.*(np.cos(theta-band.axis)-1.))
            cost += band.weight*edge*side*r**2/(r**2+(1.55*band.radius)**2)
        side = -np.expm1(2.*(np.cos(theta-self.centre)-1.))
        persistence = min(1., sum(b.weight for b in self.regional.bands)/2.)
        flank = 4.*np.tanh(cost/2.) + persistence*1.1*np.log1p((side*r/(.55*self.reach))**2)
        focus = ((self.zoom-1.)/4.5)**3
        # A sparse radial survey does not locate an outer edge. Only in
        # narrow corridors bring the taper in to the survey length scale.
        horizon = max(1.05*self.reach, .25*self.regional.earth.rho_max*(1.-focus))
        outer = (r/horizon)**4
        attenuation = .7 + .3*(focus+outer)/(1.+outer)
        return self.tail_weight*(attenuation*flank + .8*np.log1p(outer))

    def correction(self, x):
        # Keep memory linear in the number of radial plus angular terms
        # when evaluating a large map.
        radial, angular = self.factors(x)
        fitted = (radial @ self.coefficients.reshape(radial.shape[1], -1))*angular
        return fitted.sum(axis=1)

    def change(self, x):
        return self.correction(x) - self.attenuation(x)


def corridor(data, earth):
    """Require independent spatial support before increasing angular freedom."""
    x = footprints._chart(data.xy, earth)
    r = np.linalg.norm(x, axis=1)
    good = (~data.censored | data.interval) & (r > 0.)
    points, inverse = np.unique(x[good], axis=0, return_inverse=True)
    if len(points) <= 16:
        return None
    radius = np.linalg.norm(points, axis=1)
    lo, hi = np.quantile(radius, [.1, .9])
    strength = min(1., (len(points)-16.)/72.)*min(1., np.log2(hi/lo)/2.)
    if strength <= 1.e-10:
        return None
    y = np.where(data.interval, .5*(data.log_value+data.interval_log_upper), data.log_value)[good]
    z = np.array([np.median(y[inverse.ravel() == i]) for i in range(len(points))])
    mass = points*np.exp(.5*(z-z.max()))[:, None]
    pole = mass.sum(axis=0)
    concentration = np.linalg.norm(pole)/np.linalg.norm(mass, axis=1).sum()
    if concentration < 1.e-10:
        return None  # No identifiable pole to anchor the periodic correction.
    centre = np.arctan2(*pole)
    zoom = np.clip((.11/max(.01, 1.-concentration))**1.2, 1., 5.5)
    zoom = 1. + (zoom-1.)*min(1., 4.*np.median(radius)/radius.max())
    regional = RegionalFlanks.from_training(data, earth.vent_latitude)
    return Transport(centre, 1.+strength*(zoom-1.), np.median(radius), radius.max(), strength, regional)


def _continuation(shape, transport):
    # Do not impose a second tail on every field just because sampling stops.
    # Restrict the extra attenuation to a projected global blanket, or a
    # narrow, well sampled fan susceptible to large distal corrections.
    a = np.arange(120)*np.pi/60.
    axis = shape.earth.axis_scale
    rim = .95*shape.earth.rho_max*np.c_[axis*np.sin(a), np.cos(a)/axis]
    far = shape.log_cm(rim).max()
    risk = expit(4.*(far - np.log(.05)))
    narrow = (transport.zoom-1.)/4.5
    return replace(transport, tail_weight=transport.strength*max(risk, narrow**3))


def _slopes(shape, transport, *, field=False):
    """Discourage radial reversals while permitting gradual turns and saddles."""
    angles = transport.centre + np.arange(72)*np.pi/36.
    radii = np.geomspace(.02*transport.scale, 2.8*transport.reach, 38)
    points = (radii[:, None, None]*np.c_[np.sin(angles), np.cos(angles)]).reshape(-1, 2)
    axis = shape.earth.axis_scale
    start = shape.log_cm(points*[axis, 1./axis]) - transport.attenuation(points)

    def difference(a):
        return (a[len(angles):]-a[:-len(angles)])/np.log(radii[1]/radii[0])
    # Narrowing the angular basis without retaining radial decay lets a
    # nearly level centreline close in a cusp. Scale the fraction of the
    # background slope that steering may cancel with the fourth root of
    # the angular bandwidth. Keep the signed survey convention for replay.
    fraction = .85 / transport.zoom**.25 if field else .85
    return fraction*difference(start), difference(transport.design(points))


def _objective(data, prior, matrix, slopes, background, normalization):
    """Score the original observation, also for interval and overshot sections."""
    slope, basis = slopes

    def evaluate(coef):
        z = prior + matrix @ coef
        if normalization is not None:
            mass, nodes = normalization
            ln = mass + nodes @ coef
            shift = logsumexp(ln)
            z -= shift
        total = np.logaddexp(z, background)
        loss, score = footprints.event(data, total, robust=1.5)
        grad = score*np.exp(z-total)
        derivative = grad @ matrix
        if normalization is not None:
            derivative -= grad.sum()*(np.exp(ln-shift) @ nodes)
        excess = np.maximum(0., slope + basis @ coef)
        return (loss.sum()+.5*(coef @ coef)+6.*(excess @ excess),
                derivative+coef+12.*(excess @ basis))
    return evaluate


def _worst_indent(logs, radii, *, near_peak=False, fine=False):
    """Approximate inward turns over 2% of the outer loop on a training mesh."""
    # Interleave contours at roughly half a doubling. Measure relative
    # to the core so recalibration cannot choose which bends to hide.
    spacing = .35 / 16 if fine else .35
    levels = logs[0, 0] - np.arange(spacing, min(14., max(3., logs[0, 0]+3.)), spacing)
    if near_peak and not fine:
        levels = np.r_[logs[0, 0] - .35*np.arange(1, 4)/4, levels]
    envelope = np.maximum.accumulate(logs[::-1], axis=0)[::-1]
    # Each radial envelope is decreasing. Invert all levels without a
    # radius x bearing x level comparison cube. Take the outer crossing.
    idx = np.array([np.searchsorted(-ray, -levels, side="right") for ray in envelope.T])
    usable = np.all((idx > 0) & (idx < len(radii)), axis=0)
    if not usable.any():
        return 0.
    i = idx[:, usable]
    ray = np.arange(logs.shape[1])[:, None]
    a, b = logs[i-1, ray], logs[i, ray]
    radius = radii[i-1]+(radii[i]-radii[i-1])*(a-levels[usable])/(a-b)
    # Complex coordinates in positive orientation. Interpolate by arc
    # length rather than by angle or by the number of contour vertices.
    rings = radius*np.exp(2j*np.pi*ray/len(ray))
    rings = np.vstack([rings, rings[:1]])
    arc = np.vstack([np.zeros(rings.shape[1]), np.abs(np.diff(rings, axis=0)).cumsum(axis=0)])
    samples = 500 if fine else 250
    step = samples // 50
    x = np.arange(samples)/samples
    p = np.vstack([np.interp(x*length[-1], length, ring) for length, ring in zip(arc.T, rings.T)])
    incoming = p - np.roll(p, step, axis=1)
    turn = np.angle(np.roll(incoming, -step, axis=1)*incoming.conj(), deg=True)
    return max(0., -turn.min())


def _screen(shape, transport, *, near_peak=False):
    """Check the proposed field before the monotone calibration."""
    a = np.arange(180)*np.pi/90. + transport.centre
    axis = shape.earth.axis_scale
    r = np.r_[0., np.geomspace(.0005*transport.scale, shape.earth.rho_max, 144)]
    pts = (r[:, None, None]*np.c_[np.sin(a), np.cos(a)]).reshape(-1, 2)
    if shape.core is None:
        logs = shape.log_cm(pts*[axis, 1./axis]) + transport.change(pts)
    else:
        logs = replace(shape, transport=transport).log_cm(pts*[axis, 1./axis])
    bend = _worst_indent(logs.reshape(len(r), -1), r, near_peak=near_peak)
    return bend, float(logs.max() - logs[0])


def fit(shape, data, *, conditional=None, core=False, backtrack=False):
    """Use only the owner's sites or bounded excesses to steer the correction."""
    if shape.pooled:
        return shape  # Membership in an unresolved split is not a measured direction.
    transport = corridor(data, shape.earth)
    if transport is None:
        return shape
    original = shape
    if conditional is None:
        # Where the annuli do not establish an empty flank, test one
        # extra doubling before steepening the unsupported thin tail.
        delay = 1. - min(1., sum(b.weight for b in transport.regional.bands))
        shape = replace(shape, guard=phase_flanks.learn(data, shape.earth),
                        taper_log_cm=shape.taper_log_cm - delay*np.log(2.))
        background = -np.inf
    else:
        data, background = conditional.data, conditional.background
    transport = _continuation(shape, transport)
    x = footprints._chart(data.xy, shape.earth)
    prior = shape.log_cm(data.xy) - transport.attenuation(x)
    matrix = transport.design(x)
    normalization = None
    if conditional is not None and conditional.target is not None:
        axis = shape.earth.axis_scale
        nodes = conditional.nodes
        baseline = shape.log_cm(nodes*[axis, 1./axis]) - transport.attenuation(nodes)
        mass = baseline + conditional.log_area - np.log(conditional.target)
        normalization = mass, transport.design(nodes)
    slopes = _slopes(shape, transport, field=isinstance(data, footprints.FieldEvidence))
    score = _objective(data, prior, matrix, slopes, background, normalization)
    result = minimize(score, np.zeros(matrix.shape[1]), jac=True, method="L-BFGS-B",
                      options={"ftol": 1.e-10, "maxiter": 500})
    if not result.success or not np.isfinite(result.fun):
        raise ArithmeticError("Phase transport optimization failed")
    fitted = replace(transport, coefficients=result.x)
    # An unassigned sum can contain crossing plumes. A deep saddle in
    # that sum is not evidence for a kink in one identified component.
    if conditional is not None:
        return replace(shape, transport=fitted)
    indent, peak_gain = _screen(shape, fitted)
    if backtrack and (indent >= 18. or peak_gain > 1.e-8):
        # Try the same smooth displacement with less amplitude. Never relax
        # the bend or peak test. The unsteered fit can still win on the data.
        base = footprints.event(data, original.log_cm(data.xy), robust=1.5)[0].sum()
        for fraction in (.5, .25):
            trial = replace(fitted, coefficients=result.x*fraction)
            bend, gain = _screen(shape, trial, near_peak=True)
            if bend < 18. and gain <= 1.e-8:
                z = replace(shape, transport=trial).log_cm(data.xy)
                if footprints.event(data, z, robust=1.5)[0].sum() < base:
                    fitted, indent, peak_gain = trial, bend, gain
                    break
    checks = dict(proposed_indent_deg=indent, proposed_peak_log_gain=peak_gain)
    if indent >= 18. or peak_gain > 1.e-8:
        # Roll back the taper and attenuation with the coefficients.
        return replace(original, **checks)
    steered = replace(shape, transport=fitted, **checks)
    if core:
        candidate = phase_core.propose(steered, data)
        if candidate is not None:
            adjusted = replace(steered, core=candidate)
            indent, peak_gain = _screen(adjusted, fitted)
            if indent < 18. and peak_gain <= 1.e-8:
                return replace(adjusted, proposed_indent_deg=indent, proposed_peak_log_gain=peak_gain)
    return steered
