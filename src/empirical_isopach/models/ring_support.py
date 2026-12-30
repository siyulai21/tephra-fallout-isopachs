"""Distance-dependent directional support for a single observed SPS field."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax


def _weights(distance, r):
    return distance**2 / (distance**2 + r**2)


def _lagged(near, far, fitted, resolution):
    """Does the initial axis lean toward nearby sites by more than the spread?"""
    # The transverse coordinate relative to the far bearing is a signed
    # cross product divided by |far|. Use the *bearing* of the initial
    # moment. A broad lobe shortens its vector even when its axis is wrong.
    def cross(u, v):
        return u[..., 0]*v[..., 1] - u[..., 1]*v[..., 0]

    turn = cross(far, near)
    drift = cross(far, fitted)
    concentration = np.sum(far**2, axis=-1)
    variance = 1. - concentration + resolution
    power = np.sum(fitted**2, axis=-1)
    resolved = (np.abs(turn) > np.sqrt(np.finfo(float).eps)) & (power > np.finfo(float).eps)
    return resolved & (turn*drift > 0.) & (drift**2 > power*concentration*variance)


def _stability(near, far, unit, fitted, resolution):
    """Repeat the geometric check without each distinct presence in turn.

    Hold the fitted field fixed to isolate the stability of the survey
    direction. Compute all deletions in linear time per ring.
    """
    def means(w):
        total = w @ unit
        mass = w.sum(axis=1)
        residual = total[:, None, :] - w[:, :, None]*unit
        remaining = mass[:, None] - w
        reduced = np.divide(residual, remaining[:, :, None], out=np.zeros_like(residual),
                            where=remaining[:, :, None] > 0.)
        return total/mass[:, None], reduced

    inner, inner_drop = means(near)
    outer, outer_drop = means(far)
    agrees = _lagged(inner, outer, fitted, resolution)
    repeats = _lagged(inner_drop, outer_drop, fitted[:, None, :], resolution)
    return agrees*repeats.mean(axis=1)


def _alignment(points, logs, radii, mean):
    """A crosswind thickness gradient weakens evidence for a centered survey.

    Compare radial thinning with a local plane in log radius and signed
    transverse direction. Use the residual variance ratio with effective
    residual degrees of freedom as a relative support weight.
    """
    points, inverse, counts = np.unique(points, axis=0, return_inverse=True, return_counts=True)
    # Even a single transverse comparison requires a pair of direct
    # measurements. Bounds can still identify occupied bearings.
    if len(points) < 2:
        return np.zeros(len(radii))
    if len(points) <= 3:
        return np.ones(len(radii))
    thickness = np.bincount(inverse.ravel(), weights=logs) / counts
    d = np.linalg.norm(points, axis=1)
    radial = np.column_stack([np.ones(len(d)), np.log(d)])
    transverse = (points / d[:, None]) @ (mean[:, ::-1]*[1., -1.]).T
    support = np.ones(len(radii))
    for i, r in enumerate(radii):
        w = _weights(d, r)
        df = w.sum()**2 / (w @ w) - 3.
        if df <= 0.:
            continue
        root = np.sqrt(w)[:, None]
        design = root*radial
        target = root*np.column_stack([transverse[:, i], thickness])
        coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        residual = target - design @ coef
        norm = np.linalg.norm(residual, axis=0)
        if rank < 2 or np.any(norm <= np.sqrt(np.finfo(float).eps)*np.linalg.norm(target, axis=0)):
            continue
        u, v = (residual/norm).T
        support[i] = max(0., 1. - (u @ v)**2)**(.5*df)
    return support


@dataclass(frozen=True)
class RingSupport:
    """Regularize the angular first moment of thickness on the outer rings."""

    rays: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    precision: np.ndarray

    @classmethod
    def from_training(cls, positive, measured, logs, rings, initial):
        """All nonzero positions and quadrature nodes use the same equal-area chart."""
        r = np.linalg.norm(rings[:, 0], axis=1)
        rays = rings[0] / r[0]
        points = np.unique(positive, axis=0)
        distance = np.linalg.norm(points, axis=1)
        # Two complementary views of the same survey, with equal weight
        # at d = r. Only the far view supplies the target of the penalty.
        unit = points / distance[:, None]
        far = _weights(distance, r[:, None])
        near = _weights(r[:, None], distance)
        weights = far / far.sum(axis=1, keepdims=True)
        mean = weights @ unit
        concentration = np.sum(mean**2, axis=1)
        diversity = 1. - np.sum(weights**2, axis=1)
        resolution = (2*np.pi/len(rays))**2/12.
        variance = 1. - concentration + resolution
        # The unregularized solution defines the evidence for steering
        # once, before any trial can change its own penalty.
        initial = initial.reshape(-1, len(rays))[-len(mean):]
        fitted = softmax(initial, axis=1) @ rays
        stability = _stability(near, far, unit, fitted, resolution)
        alignment = _alignment(measured, logs, r, mean)
        precision = alignment*diversity*concentration/variance
        return cls(rays, mean, variance, precision*stability)

    def score(self, logs):
        """Return the loss and its gradient in the outer rings’ log thicknesses."""
        weight = softmax(logs.reshape(-1, len(self.rays))[-len(self.mean):], axis=1)
        moment = weight @ self.rays
        delta = moment - self.mean
        # Only align disagreement exceeding the spread of the observations.
        # Shrink the displacement by its signal fraction (D - V)+ / D.
        # Above V the loss is proportional to D - 2V + V^2/D.
        distance2 = np.sum(delta**2, axis=1)
        noise = self.variance / np.maximum(self.variance, distance2)
        penalty = .5*np.mean(self.precision*distance2*(1. - noise)**2)
        gradient = delta * (self.precision*(1. - noise**2)/len(delta))[:, None]
        centred = gradient @ self.rays.T - np.sum(gradient*moment, axis=1, keepdims=True)
        return penalty, (weight*centred).ravel()
