"""Experimental directional support for a single observed SPS field."""

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax


def _weights(distance, r):
    return distance**2 / (distance**2 + r**2)


def _alignment(points, logs, radii, mean):
    """A crosswind thickness gradient weakens evidence for a centered survey.

    Compare radial thinning with a local plane in log radius and signed
    transverse direction. Use the residual variance ratio with effective
    residual degrees of freedom as a relative support weight.
    """
    points, inverse, counts = np.unique(points, axis=0, return_inverse=True, return_counts=True)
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
    def from_training(cls, positive, measured, logs, rings):
        """All nonzero positions and quadrature nodes use the same equal-area chart."""
        r = np.linalg.norm(rings[:, 0], axis=1)
        rays = rings[0] / r[0]
        points = np.unique(positive, axis=0)
        distance = np.linalg.norm(points, axis=1)
        # A location at d has half weight at r = d. Influence decays as
        # (d/r)^2 inside a distant ring and saturates outside it.
        weights = _weights(distance, r[:, None])
        weights /= weights.sum(axis=1, keepdims=True)
        mean = weights @ (points / distance[:, None])
        concentration = np.sum(mean**2, axis=1)
        # Fraction of pairs at distinct positions. An isolated ray alone
        # cannot support alignment. Allow for the variance of one angular bin.
        diversity = 1. - np.sum(weights**2, axis=1)
        variance = 1. - concentration + (2*np.pi/len(rays))**2/12.
        alignment = _alignment(measured, logs, r, mean)
        return cls(rays, mean, variance, alignment*diversity*concentration/variance)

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
