"""A bounded correction near the moving crest of a narrow transport corridor."""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import expit

from . import footprints


@dataclass(frozen=True)
class Core:
    scale: float
    amplitude: float
    ridge: CubicSpline

    def change(self, radius, values):
        """Preserve angular ordering and limit the change on the flanks."""
        u = np.log(np.maximum(radius/self.scale, 1.e-12))
        peak = self.ridge(np.maximum(-5., u))
        distance = np.maximum(0., peak-values)
        gate = expit(6.*(u+.25))
        # Broaden the very top of a narrow plume. The derivative of
        # distance - rounding is at least .05, so no new angular lobes.
        strength = min(1., self.amplitude/.25)
        width = .05+.45*gate
        rounding = .95*strength*expit(6.*(u+1.6))*distance*np.exp(-distance/width)
        # Let the crest lose thickness more slowly only once it is falling.
        # Limit the response to <1 unit of gain per unit of decline.
        drop = self.ridge(0.)-peak-np.log(1.25)
        decline = .1*np.logaddexp(0., 10.*drop)
        gain = self.amplitude*np.tanh(.8*decline/self.amplitude)
        fade = np.exp(-.5*(np.maximum(u-np.log(2.), 0.)/.3)**2)
        # Retain some curvature in the outermost tip as support runs out.
        rounding *= .5*(1.+fade)
        change = rounding + gate*gain*fade*np.exp(-(distance-rounding)/1.7)
        return np.where(radius > 0., change, 0.)


def _amplitude(shape, data):
    """Fit a signed distal discrepancy, counting each sampled position once."""
    t = shape.transport
    direct = ~data.censored
    if isinstance(data, footprints.FieldEvidence):
        direct &= ~data.reported_minimum
    xy, group = np.unique(data.xy[direct], axis=0, return_inverse=True)
    x = footprints._chart(xy, shape.earth)
    r = np.linalg.norm(x, axis=1)
    cosine = np.cos(np.arctan2(*x.T)-t.centre)
    use = (r >= t.scale) & (cosine >= np.cos(1./t.zoom))
    if use.sum() < 16:
        return 0.
    y = data.log_value[direct]
    measured = np.array([np.median(y[group.ravel() == i]) for i in np.flatnonzero(use)])
    residual = np.clip(measured-shape.log_cm(xy[use]), -1.5, 1.5)
    relative = r[use]/t.scale
    # One isolated observation or one distal transect is insufficient.
    positive = relative[residual > 0.]
    if (positive < 1.6).sum() < 4 or (positive >= 1.6).sum() < 4:
        return 0.
    weight = np.exp(-.5*(np.log(relative/2.)/.3)**2 + (cosine[use]-1.)*t.zoom**2)
    score = weight @ residual
    precision = 1.+weight @ weight
    # A regularization threshold, not a significance test on spatial rows.
    if score <= footprints.LOG2*np.sqrt(precision):
        return 0.
    return min(score/precision, np.log(1.5))


def propose(shape, data):
    """Only a screened, directly measured, concentrated corridor is eligible."""
    t = shape.transport
    if t is None or t.zoom < 4.:
        return None
    amplitude = _amplitude(shape, data)
    if amplitude <= 1.e-8:
        return None
    # Interpolate the crest height, never the bearing. The plume can
    # turn through the full forward window without an angular seam.
    u = np.linspace(-5., np.log(shape.earth.rho_max/t.scale), 129)
    a = t.centre + np.linspace(-2./t.zoom, 2./t.zoom, 201)
    axis = shape.earth.axis_scale
    unit = np.c_[axis*np.sin(a), np.cos(a)/axis]
    xy = (t.scale*np.exp(u[:, None, None])*unit).reshape(-1, 2)
    field = shape.log_cm(xy).reshape(len(u), -1)
    core = Core(t.scale, amplitude, CubicSpline(u, field.max(axis=1)))
    # All observations, including upper limits and intervals, can veto.
    before = shape.log_cm(data.xy)
    after = before+core.change(shape.earth.rho(data.xy), before)
    initial_loss = footprints.event(data, before, robust=1.5)[0].sum()
    if footprints.event(data, after, robust=1.5)[0].sum() >= initial_loss:
        return None
    return core
