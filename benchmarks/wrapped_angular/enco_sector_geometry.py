"""Area-average enclosures on offset sectors of the downwind half-disk."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import cos, pi, radians

import numpy as np

from src.empirical_isopach.models.wrapped_angular.geometry import (
    BANDS, NORMALIZED_TRANSPORT, POLAR, TAPERED_ADVECTION,
)
from .enco_moments import validate_covariance
from .enco_sector import Cells
from .sector_probability import ANGLES, ANGLE_INDEX, DIAMETER, SHAPE, radial_basis, radial_factors

EDGES = (12., 18., 26., 38., 55., 80., 115., 165., 235., 335., 475., 670., 950., 1340., 1900., 2700.)
DEGREES = (-90., -55., -32., -20., -12., -7., -4., -2., 0., 2., 4., 7., 12., 20., 32., 55., 90.)
SUBDIVISIONS = 1024
AXES = np.tile(ANGLE_INDEX, 3)


@dataclass(frozen=True)
class Wedge:
    start: float
    end: float
    left: float
    right: float

    def __post_init__(self):
        if not (0. < self.start < self.end < DIAMETER and -90. <= self.left < self.right <= 90.):
            raise ValueError("Expected a sector inside the downwind half-disk")

    @property
    def mid(self):
        return radians(.5*(self.right+self.left))

    @property
    def half(self):
        return radians(.5*(self.right-self.left))

    @property
    def area(self):
        return self.half*(self.end**2-self.start**2)

    @property
    def minimum_cosine(self):
        outer = max(abs(self.left), abs(self.right))
        return 0. if outer == 90. else cos(radians(outer))


def partition(radial=EDGES, angular=DEGREES):
    """Strict adjacent edges ensure disjoint interiors. Radius is the outer index."""
    def intervals(values):
        if (len(values) < 2 or not np.isfinite(values).all() or not (np.diff(values) > 0.).all()):
            raise ValueError("Use a strictly increasing sequence of finite edges")
        return list(zip(values[:-1], values[1:], strict=True))
    patches = tuple(Wedge(a, b, c, d) for (a, b), (c, d) in product(intervals(radial), intervals(angular)))
    area = .5*radians(angular[-1]-angular[0])*(radial[-1]**2-radial[0]**2)
    np.testing.assert_allclose(sum(r.area for r in patches), area, atol=0., rtol=1.e-13)
    return patches


def average_basis(region, design, support, slices=SUBDIVISIONS):
    if (not np.isfinite(design).all() or design[0] < BANDS[0] or design[1] <= 0.
            or design[2] not in (1., 2.) or not 0. <= support <= 1.):
        raise ValueError("Unsupported radial or angular design")
    centres = [np.full((len(ANGLES), 1), 4.)]
    widths = [np.zeros_like(centres[0])]
    terms = radial_basis(region.start, region.end, tuple(design), support, slices)
    for j, lo, hi in terms:
        phase = j*(ANGLES+region.mid)
        factors = (np.cos(phase), np.sin(phase)) if j > 0 else (np.ones_like(phase),)
        for term in factors:
            factor = (term*np.sinc(j*region.half/pi))[:, None]
            centres.append(.5*factor*(hi+lo))
            widths.append(.5*np.abs(factor)*(hi-lo))
    c, d = np.column_stack(centres), np.column_stack(widths)+1.e-12
    if (d < 0.).any():
        raise ArithmeticError("Crossing basis bounds")
    return c, d


@lru_cache(maxsize=128)
def _radial(start, end, scale, mode, slices):
    """Separate the costly shape-specific radial averages from the angular weights."""
    weights, r, q, h0, _, rim = radial_factors(start, end, scale, slices)
    reach, e, _ = SHAPE.T
    alpha = 1./(reach*(1.-e))
    along = r[:-1]*rim[1:]
    if mode == TAPERED_ADVECTION:
        along *= 1.-scale/q[:-1]
    base = (np.log(100.)-np.log1p(alpha*scale)
            + np.log1p(alpha[:, None]*q[:-1]) @ weights
            - 3.*(weights @ np.log(q[1:]/scale))
            - alpha*(weights @ (q[1:]-scale)))
    if mode == NORMALIZED_TRANSPORT:
        base -= alpha*scale*(1.-np.sqrt(1.-e**2))
    core = scale/q[:-1]
    fraction = 1.-scale/q[1:]
    return base, alpha*e*(weights @ along), e/(1.-e), h0, weights*core*fraction, weights*fraction


@lru_cache(maxsize=1024)
def transport_floor(region, scale, mode, slices=SUBDIVISIONS):
    """Uniformly valid for every unresolved variance in [0,1]."""
    if mode not in POLAR or not np.isfinite(scale) or scale < BANDS[0]:
        raise ValueError("Expected polar transport with a supported radius")
    base, advect, ratio, h0, short, long = _radial(region.start, region.end, scale, mode, slices)
    avg_cos = cos(region.mid)*np.sinc(region.half/pi)
    minimum = region.minimum_cosine
    if not (0. <= minimum <= avg_cos+1.e-14 <= 1.+2.e-14):
        raise ArithmeticError("Offset sector outside the supported half-disk")
    deflection = 1.-h0*avg_cos
    worst = 1.-h0*minimum
    main = base+advect*avg_cos-3.*np.log1p(ratio*(short @ ((worst/2.)**3)))
    finite = main-3.*np.log1p(ratio*(short @ deflection))
    extended = main-3.*np.log1p(ratio*(long @ deflection))
    return np.concatenate((main, finite, extended))-1.e-10


@dataclass(frozen=True)
class Geometry:
    centre: np.ndarray
    radius: np.ndarray
    base: np.ndarray


def geometry(design, continuation):
    patches = partition()
    if patches[0].start < continuation.inner_radius_km:
        raise ValueError("Sectors cross the inner continuation")
    centres, widths = zip(*(average_basis(x, design, continuation.support) for x in patches), strict=True)
    base = np.array([np.log(x.area*1.e-5)+transport_floor(x, design[0], continuation.mode) for x in patches])
    return Geometry(np.stack(centres, axis=1), np.stack(widths, axis=1), base.T.copy())


def conditional(geo, posterior, selected):
    """All observations must be complete log readings. No box conditioning here."""
    validate_covariance(posterior)
    iv = np.asarray(selected)
    if (len(posterior.influence) or len(posterior.beta) != len(AXES)
            or iv.ndim != 1 or not np.issubdtype(iv.dtype, np.integer) or not len(iv)
            or (iv < 0).any() or (iv >= len(AXES)).any() or len(np.unique(iv)) != len(iv)):
        raise ValueError("Expected unique shape indices and a point-only survey")
    c = geo.centre[AXES[iv]]
    d = geo.radius[AXES[iv]]
    b = posterior.beta[iv, :, None]
    m = geo.base[iv]+(c @ b-d @ np.abs(b))[:, :, 0]
    L = np.linalg.cholesky(posterior.covariance)
    return Cells(m, c @ L, d)
