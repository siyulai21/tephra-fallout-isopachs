"""Positive density floors and independent log-thickness cell means on a fallout annulus."""

from dataclasses import dataclass
from functools import cached_property
from math import factorial

import numpy as np
from scipy.special import gammainc, i0

from .calibration_design import EARTH, FIELDS
from .calibration_receipts import require

TRUTH_STEPS = 32
MODEL_STEPS = 12
ANNULUS = (2., 1024.)
PARTITIONS = ((96, 192), (192, 384))


def subcentres(edges, steps):
    """Interior midpoints in each interval of a supplied grid."""
    return (edges[:-1, None]+np.diff(edges)[:, None]*((np.arange(steps)+.5)/steps)).ravel()


def average(array, steps):
    """Unweighted means of disjoint square blocks on the log-radius and bearing grid."""
    n, m = array.shape
    return array.reshape(n//steps, steps, m//steps, steps).mean(axis=(1, 3))


@dataclass(frozen=True)
class Cells:
    rings: int
    bearings: int

    @cached_property
    def logs(self):
        return np.linspace(*np.log(ANNULUS), self.rings+1)

    @cached_property
    def angles(self):
        # Relative to the true layout orientation.
        return np.linspace(0., 2.*np.pi, self.bearings+1)

    @cached_property
    def h(self):
        return (self.logs[-1]-self.logs[0])/self.rings

    @cached_property
    def b(self):
        return 2.*np.pi/self.bearings

    def error(self, radial, angular, steps):
        return (self.h**2*radial+self.b**2*angular)/(24*steps**2)


def cosine_floor(midpoint, halfwidth):
    """The farthest bearing from zero realizes the minimum, including any interior antipode."""
    distance = np.abs((midpoint+np.pi) % (2.*np.pi)-np.pi)
    return np.cos(np.minimum(np.pi, distance+halfwidth))


def total(shape):
    return sum(p.volume for p in FIELDS[shape])


def gamma_factor(pulse, radii, volume):
    """Pulse contribution to normalized log-radius density before angular modulation."""
    p, scale = pulse.shape, pulse.scale
    require(isinstance(p, int) and p > 0, "Expected the integer-shape analytic pulses")
    x = radii/scale
    return ((pulse.volume/volume)*x**p*np.exp(-x) /
            (2.*np.pi*factorial(p-1)*gammainc(p, EARTH.rho_max/scale)))


def direction(pulse, radii):
    return np.deg2rad(pulse.offset+pulse.turn*radii/(radii+50.))


def density_floor(shape, cells):
    """Bound W below in every cell, adding pulse floors before multiplying by cell size."""
    radii = np.exp(cells.logs)
    bearings = subcentres(cells.angles, 1)
    bound = np.zeros((cells.rings, cells.bearings))
    for pulse in FIELDS[shape]:
        radial = gamma_factor(pulse, radii, total(shape))
        smallest = np.minimum(radial[:-1], radial[1:])
        first = pulse.concentration*radii/(radii+15.)
        last = 1.-(radii/EARTH.rho_max)**2
        low, high = first[:-1]*last[1:], first[1:]*last[:-1]
        phi = direction(pulse, radii)
        center = .5*(phi[:-1]+phi[1:])
        half = .5*(cells.b+np.abs(np.diff(phi)))
        c = cosine_floor(bearings-center[:, None], half[:, None])
        factor = np.exp(np.minimum(low[:, None]*c, high[:, None]*c))
        bound += (smallest/i0(high))[:, None]*factor
    return bound


def density(shape, radii, bearings):
    """The exact analytic formula in linear density units, using relative bearings."""
    value = np.zeros((len(radii), len(bearings)))
    for pulse in FIELDS[shape]:
        k = pulse.concentration*radii/(radii+15.)*(1.-(radii/EARTH.rho_max)**2)
        radial = gamma_factor(pulse, radii, total(shape))/i0(k)
        angle = bearings[None, :]-direction(pulse, radii)[:, None]
        np.cos(angle, out=angle)
        angle *= k[:, None]
        np.exp(angle, out=angle)
        value += radial[:, None]*angle
    return value


def from_density(shape, values, radii):
    """Convert normalized log-radius density to natural log centimetres."""
    return np.log(values)+np.log(1.e5*total(shape))-2.*np.log(radii)[:, None]


def truth_error(shape, cells, steps=TRUTH_STEPS):
    """Midpoint error per radial interval after bounding both log-sum derivatives."""
    high = np.exp(cells.logs[1:])
    v2 = (high/EARTH.rho_max)**2
    first, second, angular = [], [], []
    for pulse in FIELDS[shape]:
        x = high/pulse.scale
        turn = abs(np.deg2rad(pulse.turn))*.25
        k = pulse.concentration
        k1, k2 = k*(.25+2.*v2), k*(.25+5.*v2)
        first.append(abs(pulse.shape-2)+x+2.*k1+k*turn)
        second.append(x+2.*k2+k1**2+2.*k1*turn+k*(turn+turn**2))
        angular.append(k)
    cz = np.max(second, axis=0)+np.max(first, axis=0)**2
    return cells.error(cz, max(angular)+max(angular)**2, steps)


@dataclass
class CellTruth:
    means: np.ndarray
    weights: np.ndarray
    error: np.ndarray
    node_ratio: float


def cell_truth(shape, cells, steps=TRUTH_STEPS, chunk=3):
    """Check every midpoint against its analytical cell density floor."""
    floor = density_floor(shape, cells)
    require(np.all(floor > 0.), "An analytic density floor vanished")
    means = np.empty_like(floor)
    worst = 0.
    angles = subcentres(cells.angles, steps)
    for start in range(0, cells.rings, chunk):
        stop = min(start+chunk, cells.rings)
        radii = np.exp(subcentres(cells.logs[start:stop+1], steps))
        raw = density(shape, radii, angles)
        minima = raw.reshape(stop-start, steps, cells.bearings, steps).min(axis=(1, 3))
        worst = max(worst, float((floor[start:stop]/minima).max()))
        means[start:stop] = average(from_density(shape, raw, radii), steps)
    require(np.isfinite(means).all() and np.isfinite(worst), "Invalid cell means")
    return CellTruth(means, floor*(cells.h*cells.b), truth_error(shape, cells, steps), worst)
