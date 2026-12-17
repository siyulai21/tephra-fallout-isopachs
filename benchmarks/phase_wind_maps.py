"""Whole-plane map medians and contour overlap for the two-wind experiment."""
from functools import lru_cache
from math import pi

import numpy as np
from scipy.integrate import quad

from .phase_winds import (BEARING, H, LEVELS, PAIR, SCALE, U, V, library_volumes,
                          lobe, truth_lobes, truth_volume, unit_volume)


def full_median(fields, weight, target=.5):
    order = np.argsort(fields, axis=0, kind="stable")
    cdf = weight[order].cumsum(axis=0)
    cols = np.arange(fields.shape[1])
    return fields[order[np.argmax(cdf >= target, axis=0), cols], cols]


def map_median(fields, weight):
    """Discard no answer on the basis of a small weight alone.

    Put all omitted mass first and last. Where those two medians disagree, redo the
    column on the entire support. No normalization of the short list.
    """
    top = weight.argmax()
    if weight[top] > .5:
        return fields[top]
    keep = np.flatnonzero(weight > 1e-10)
    tail = weight[weight <= 1e-10].sum()
    part = fields[keep]
    order = np.argsort(part, axis=0, kind="stable")
    cdf = weight[keep][order].cumsum(axis=0)
    cols = np.arange(fields.shape[1])
    # Also fall back near exact floating-point ties.
    low = part[order[np.argmax(cdf >= .5-tail-1e-12, axis=0), cols], cols]
    high = part[order[np.argmax(cdf >= .5+1e-12, axis=0), cols], cols]
    uncertain = low != high
    if uncertain.any():
        low[uncertain] = full_median(fields[:, uncertain], weight)
    return low


def radial_grid(n):
    """Product rule for integrating cm to km³ over the plane."""
    x, w = np.polynomial.legendre.leggauss(n)
    u = .5*(x+1)
    r = 25*u/(1-u)
    angles = n*3//2
    areas = .5*w*25/(1-u)**2*r * 2*pi/angles * 1e-5
    return np.repeat(r, angles), np.tile(np.arange(angles)*360/angles, n), np.repeat(areas, angles)


def field_values(r, theta):
    g = lobe(r[None, :], theta[None, :], SCALE[:, None], BEARING[:, None])
    return H[:, None]*(.65*g[U] + .35*g[V])[PAIR]


def contours(terms, angles):
    """Radii of the summed field along each bearing, two levels per field."""
    theta = np.arange(angles)*360/angles
    slopes = [(h, (1-tilt*np.cos(np.deg2rad(theta-axis)))/length)
              for h, length, axis, tilt in terms]
    levels = np.array(LEVELS)[None, :, None]
    size = np.broadcast_shapes(levels.shape, *(np.broadcast_shapes(h.shape, slope.shape)
                                              for h, slope in slopes))
    low = np.zeros(size)
    high = np.full(size, 1024.)
    for _ in range(36):
        mid = (low+high)*.5
        above = sum(h*np.exp(-mid*slope) for h, slope in slopes) >= levels
        low = np.where(above, mid, low)
        high = np.where(above, high, mid)
    if not (np.all(low > 0) and np.all(high < 1024)):
        raise ValueError("Unbracketed isopach")
    return (low+high)*.5


def truth_contours(world, angles):
    return contours([(np.array(h), length, axis, tilt)
                     for h, length, axis, tilt in truth_lobes(world)], angles)[0]


def library_contours(angles):
    terms = []
    for f, index in ((.65, U[PAIR]), (.35, V[PAIR])):
        terms.append(((H*f)[:, None, None], SCALE[index, None, None],
                      BEARING[index, None, None], .65))
    return contours(terms, angles)


def area(radii):
    return pi*np.mean(radii**2, axis=-1)


def overlap(predicted, true):
    return area(np.minimum(predicted, true)) / area(np.maximum(predicted, true))


@lru_cache(maxsize=3)
def grid(n):
    r, theta, cell = radial_grid(n)
    fields = field_values(r, theta)
    rings = library_contours(n*3).reshape(len(H), -1)
    return fields, cell, rings


@lru_cache(maxsize=None)
def actual_rings(world, n):
    return truth_contours(world, n*3)


def map_statistics(world, weights, n):
    fields, cell, rings = grid(n)
    volume = map_median(fields, weights) @ cell
    radii = map_median(rings, weights).reshape(len(LEVELS), -1)
    return volume, overlap(radii, actual_rings(world, n))


def grid_error(world, a, b):
    return abs(a[0]-b[0])/truth_volume(world), max(abs(a[1]-b[1]))


def maps(world, weights):
    rough, fine = (map_statistics(world, weights, n) for n in (32, 64))
    dv, da = grid_error(world, rough, fine)
    last_dv, last_da = dv, da
    refined = max(dv, da) > .005
    if refined:
        finer = map_statistics(world, weights, 128)
        last_dv, last_da = grid_error(world, fine, finer)
        fine = finer
    v, (i1, i10) = fine
    return dict(map_km3=v, map_error=abs(v/truth_volume(world)-1), iou1=i1, iou10=i10,
                initial_dv=dv, initial_diou=da, refined=int(refined), last_dv=last_dv,
                last_diou=last_da, unstable=int(max(last_dv, last_da) > .005))


def check_geometry(worlds):
    r, theta, areas = radial_grid(64)
    fields, cell, _ = grid(64)
    errors = abs((fields @ cell)/library_volumes() - 1)
    worst = errors.max()
    for world in worlds:
        total = sum(h*lobe(r, theta, length, axis, tilt)
                    for h, length, axis, tilt in truth_lobes(world))
        worst = max(worst, abs(total @ areas / truth_volume(world)-1))
    if worst > 1e-5:
        raise ValueError(f"Recheck whole-plane quadrature, relative error {worst}")
    return worst


def transferred_volume():
    """Volume reassigned outside 11 km in the observationally identical split.

    For s = (1-b*cos(theta))/L, integrate r exp(-s r) q(r) by averaging
    its survival integral above a threshold uniform on [11, 26].
    """
    def integrand(theta):
        rate = (1-.65*np.cos(theta))/12
        def primitive(r):
            return -(2+rate*r)*np.exp(-rate*r)/rate**3
        return (primitive(26)-primitive(11))/15
    fraction = .4*28*1e-5
    moved = fraction*quad(integrand, 0, 2*pi, epsabs=1e-10, epsrel=1e-11)[0]
    return moved, moved/(28*unit_volume(12))
