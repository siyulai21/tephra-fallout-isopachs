"""Pairwise distinguishability of independent, possibly censored Gaussian observations."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.signal import fftconvolve
from scipy.special import log_ndtr, ndtr

from .calibration_receipts import require

TRUNCATE = 8.
PAD = 1.e-8
MASS_TOL = 1.e-9


def normal_interval(low, high):
    """Reflect the upper tail and avoid subtracting CDFs near one."""
    flip = np.asarray(low) > 0.
    return ndtr(np.where(flip, -low, high)) - ndtr(np.where(flip, -high, low))


def flag_pairs(mu, nu, sd, low, high):
    """Paired log probabilities of the atoms, omitting absent thresholds."""
    means = np.array([mu, nu])
    if np.isfinite(low):
        yield log_ndtr((low-means)/sd)
    if np.isfinite(high):
        yield log_ndtr((means-high)/sd)


def affinity(mu, nu, sd, low, high):
    center = .5*(mu+nu)
    shared = normal_interval((low-center)/sd, (high-center)/sd)
    atoms = sum(np.exp(pair.mean()) for pair in flag_pairs(mu, nu, sd, low, high))
    return atoms + np.exp(-.125*((nu-mu)/sd)**2)*shared


def direct_affinity(mu, nu, sd, low, high):
    """Independent integration of the geometric mean of two Gaussian densities."""
    def integrand(x):
        z, w = (x-mu)/sd, (x-nu)/sd
        return np.exp(-.25*(z*z+w*w))/(np.sqrt(2*np.pi)*sd)

    edge = .5*(mu+nu)
    cuts = [low, edge, high] if low < edge < high else [low, high]
    total = sum(quad(integrand, x, y, epsabs=1.e-13, epsrel=1.e-13)[0]
                for x, y in zip(cuts[:-1], cuts[1:], strict=True))
    for x, sign in ((low, 1.), (high, -1.)):
        total += np.sqrt(ndtr(sign*(x-mu)/sd)*ndtr(sign*(x-nu)/sd))
    return total


def analytic(mu, nu, sd, low, high):
    require(mu.shape == nu.shape and mu.ndim == 1 and len(mu) and sd > 0. and low < high,
            "Expected two nonempty vectors, positive noise and ordered thresholds")
    values = np.array([affinity(x, y, sd, low, high) for x, y in zip(mu, nu, strict=True)])
    checks = np.array([direct_affinity(x, y, sd, low, high) for x, y in zip(mu, nu, strict=True)])
    product = min(1., np.prod(values))
    gaussian = 2*ndtr(np.linalg.norm(nu-mu)/(2*sd))-1.
    ceiling = np.sqrt((1.-product)*(1.+product))
    return dict(gaussian_tv=gaussian, affinity=product, hellinger_ceiling=ceiling,
                analytic_ceiling=min(gaussian, ceiling), max_affinity_error=np.max(np.abs(values-checks)))


@dataclass
class Histogram:
    start: int                   # Bin k has center k*h.
    masses: np.ndarray           # One row per law.
    max_mass_error: float = 0.
    max_negative: float = 0.


def single(mu, nu, sd, low, high, h):
    """Integrate each continuous log ratio bin exactly under both Gaussian laws."""
    mid = .5*(nu+mu)
    d = (nu-mu)/sd
    left = max((low-mid)/sd, -TRUNCATE-.5*abs(d))
    right = min((high-mid)/sd, TRUNCATE+.5*abs(d))
    atoms = [(int(np.rint((p[1]-p[0])/h)), np.exp(p)) for p in flag_pairs(mu, nu, sd, low, high)]
    pieces = [(k, pair[:, None]) for k, pair in atoms]
    expected = sum((pair for _, pair in atoms), np.zeros(2))
    if left < right:
        offset = np.array([.5*d, -.5*d])
        mass = normal_interval(left+offset, right+offset)
        expected += mass
        if d == 0.:
            pieces.append((0, mass[:, None]))
        else:
            least, most = sorted(int(np.rint(d*x/h)) for x in (left, right))
            edges = ((np.arange(least, most+2)-.5)*h/d).clip(left, right)
            bottom, top = np.minimum(edges[:-1], edges[1:]), np.maximum(edges[:-1], edges[1:])
            pieces.append((least, normal_interval(bottom+offset[:, None], top+offset[:, None])))
    first = min(k for k, _ in pieces)
    stop = max(k+p.shape[1] for k, p in pieces)
    bins = np.zeros((2, stop-first))
    for k, mass in pieces:
        bins[:, k-first:k-first+mass.shape[1]] += mass
    error = np.max(np.abs(bins.sum(axis=1)-expected))
    require(np.isfinite(bins).all() and bins.min() >= 0. and error < MASS_TOL, "Invalid sensor bins")
    return Histogram(first, bins, error)


def convolve(first, second):
    """A sum of independent rounded log ratios. Track numerical error before clipping."""
    a, b = first.masses, second.masses
    expected = a.sum(axis=1)*b.sum(axis=1)
    if min(a.shape[1], b.shape[1]) <= 16:
        bins = np.stack([np.convolve(p, q) for p, q in zip(a, b, strict=True)])
    else:
        bins = fftconvolve(a, b, axes=1)
    error = np.max(np.abs(bins.sum(axis=1)-expected))
    negative = -np.minimum(bins, 0.).sum(axis=1).min()
    require(error < MASS_TOL and negative < MASS_TOL, "Convolution accuracy check failed")
    return Histogram(first.start + second.start, np.maximum(bins, 0.),
                     max(first.max_mass_error, second.max_mass_error, error),
                     max(first.max_negative, second.max_negative, negative))


def combine(parts):
    """Balanced product tree limits repeated convolutions of large arrays."""
    while len(parts) > 1:
        result = [convolve(a, b) for a, b in zip(parts[::2], parts[1::2])]
        if len(parts) % 2:
            result.append(parts[-1])
        parts = result
    return parts[0]


def bracket(histogram, n, h):
    """Bound overlap by likelihood-ratio chords and by coarsening to summed bins."""
    p, q = histogram.masses
    center = (np.arange(len(p))+histogram.start)*h
    radius = n*h/2.
    # On sign-determined bins the smaller density is identified without
    # exponentiating a potentially extreme ratio.
    lower = p[center >= radius].sum()+q[center <= -radius].sum()
    middle = np.abs(center) < radius
    a, b = center[middle]-radius, center[middle]+radius
    lower += np.sum((np.expm1(b)*p[middle]+np.expm1(-a)*q[middle])/np.expm1(2.*radius))
    discarded = 2.*n*ndtr(-TRUNCATE)
    upper = np.minimum(p, q).sum()+discarded
    mass_error = max(histogram.max_mass_error, abs(1.-p.sum()), abs(1.-q.sum()))
    require(mass_error < MASS_TOL and lower <= upper+PAD, "Invalid combined bounds")
    return dict(h=h, bins=len(p), max_negative=histogram.max_negative, mass_error=mass_error,
                tail_bound=discarded, tv_low=max(0., 1.-upper-PAD), tv_high=min(1., 1.-lower+PAD))


def distance(mu, nu, sd, low, high, h):
    parts = [single(x, y, sd, low, high, h) for x, y in zip(mu, nu, strict=True)]
    return bracket(combine(parts), len(parts), h)
