"""Separate radial and angular cell averages for a single whole-disk coefficient vector."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.special import gammaincc

from src.empirical_isopach.models.wrapped_angular.geometry import (
    BANDS, LOCAL_DIRECTION, NORMALIZED_TRANSPORT, SCALES, SHAPES, TAPERED_ADVECTION, heat_weights,
    log_planar_amplification,
)
from .calibration_design import EARTH, FIELDS
from .calibration_oracle_cells import MODEL_STEPS, Cells, subcentres, total, truth_error
from .calibration_oracle_dilution import ECCENTRICITIES, MODEL_DIAMETER, harmonics, log_term, term_counts
from .calibration_receipts import require

PARTITIONS = ((128, 192), (256, 384))
RANGE = (2., 8192.)
BASE_STEPS = 64
BASIS_STEPS = 512
HARMONICS = 8
SHAPE_COUNT = 3*len(SHAPES)
MEAN_INDEX = np.arange(SHAPE_COUNT)
# The dilution has no reach dependence. The 882 columns reduce to 147.
DILUTION = (MEAN_INDEX//len(SHAPES))*49+MEAN_INDEX % 49
REACH, ECC, BEARING = np.tile(np.asarray(SHAPES), (3, 1)).T
ALPHA = 1./(REACH*(1.-ECC))


@dataclass(frozen=True)
class Grid(Cells):
    """Partition the full 2–8192 km annulus, retaining only complete exterior rings."""

    start: int = 0

    @cached_property
    def logs(self):
        return np.linspace(*np.log(RANGE), self.start+self.rings+1)[self.start:]

    def outer(self, inner):
        require(self.start == 0 and 0. <= inner < RANGE[1], "Unexpected inner continuation radius")
        start = int(np.searchsorted(np.exp(self.logs), inner))
        require(start < self.rings, "Empty outer annulus")
        return Grid(self.rings-start, self.bearings, start)

    def mass(self, name):
        """Report separate omissions. Use complementary gamma functions in the outer tail."""
        inner = float(np.exp(self.logs[0]))
        left = right = 0.
        for pulse in FIELDS[name]:
            factor = pulse.volume/total(name)
            left += factor*pulse.fraction(inner)
            k, length = pulse.shape, pulse.scale
            rim = gammaincc(k, EARTH.rho_max/length)
            right += factor*(gammaincc(k, RANGE[1]/length)-rim)/(1.-rim)
        return dict(first_radius=inner, inner_fraction=left, outer_fraction=right,
                    annulus_fraction=1.-left-right, dropped_rings=self.start)


def angles(grid, orientation):
    return orientation+subcentres(grid.angles, 1)


def angular(grid, orientation):
    """Cell averages of 1, cos, sin, ..., cos(8 θ), sin(8 θ), in absolute bearing."""
    matrix = harmonics(angles(grid, orientation), HARMONICS)
    orders = np.r_[0, np.repeat(np.arange(1, HARMONICS+1), 2)]
    return matrix*np.sinc(orders/grid.bearings)


@dataclass
class Basis:
    radial: np.ndarray
    harmonic: np.ndarray

    def rows(self, angular_mean, section=slice(None)):
        """Explicit cell rows for the independent residual check."""
        return self.radial[section, None, :]*angular_mean[None, :, self.harmonic]


def radial_basis(grid, scale, power, context, steps=BASIS_STEPS):
    """A radial average per basis column. Both sine and cosine share a multiplier."""
    radii = np.exp(subcentres(grid.logs, steps))
    require(np.all(radii >= context.inner_radius_km), "Entered the omitted core")
    rim = np.sqrt(1.-(radii/MODEL_DIAMETER)**2)
    h = radii/np.hypot(radii, scale)*rim
    square = radii[:, None]**2
    step = (2./np.sqrt(3.))*square/(square+BANDS**2)
    coefficients = heat_weights(power)
    reference = 1.+sum(h**(2*j)/j**(2*power) for j in (1, 2, 3))
    raw = sum(value**2*h**(2*j) for j, value in enumerate(coefficients))
    match = np.sqrt(reference/raw)
    columns, indices = [np.full((grid.rings, 1), 4.)], [0]
    for j, value in enumerate(coefficients):
        g = step*(value*match*h**j)[:, None]
        radial = g.reshape(grid.rings, steps, len(BANDS)).mean(axis=1)
        for index in ((0,) if j == 0 else (2*j-1, 2*j)):
            columns.append(radial)
            indices.extend([index]*len(BANDS))
    if context.support:
        local = radii/np.hypot(radii, BANDS[0])*rim
        for j in (1, 2, 3):
            length = BANDS[2] if j == 1 else BANDS[1]
            taper = (length/np.hypot(radii, length))**j
            weight = context.support*(local**j-h**j)*taper/j
            radial = weight.reshape(grid.rings, steps).mean(axis=1)
            columns.extend((radial, radial))
            indices.extend((2*j-1, 2*j))
    return Basis(np.column_stack(columns), np.asarray(indices))


def coefficients(grid, scale, mode, steps=BASE_STEPS):
    """Averaged isotropic, cosine and sine parts for all 882 original mean indices."""
    require(mode in (LOCAL_DIRECTION, NORMALIZED_TRANSPORT, TAPERED_ADVECTION), "Unknown transport")
    radii = np.exp(subcentres(grid.logs, steps))
    q = np.hypot(scale, radii)
    amp, order = np.unique(ALPHA, return_inverse=True)
    scalar = np.log(100.)-3.*np.log(q/scale)[:, None]
    scalar = scalar+np.log1p(q[:, None]*amp)-np.log1p(scale*amp)-(q-scale)[:, None]*amp
    head = scalar.reshape(grid.rings, steps, -1).mean(axis=1)[:, order]
    if mode == NORMALIZED_TRANSPORT:
        head -= log_planar_amplification(scale, REACH, ECC)
    axial = radii*np.sqrt(1.-(radii/MODEL_DIAMETER)**2)
    if mode == TAPERED_ADVECTION:
        axial *= 1.-scale/q
    dipole = axial.reshape(grid.rings, steps).mean(axis=1)[:, None]*(ALPHA*ECC)
    return np.stack([head, dipole*np.cos(BEARING), dipole*np.sin(BEARING)], axis=1)


def corrections(grid, orientation, scale, context, steps=MODEL_STEPS, chunk=4):
    """Average the full dilution, including the common cubic in both extended blocks."""
    n, m = grid.rings, grid.bearings
    require(m % 16 == 0 and len(ECCENTRICITIES) == 3 and len(context.upwind_variance) == 16,
            "Changed transported bearings")
    values = np.zeros((n, m, 3, 49))
    cos = np.cos(orientation+subcentres(grid.angles, steps))
    for start in range(0, n, chunk):
        end = min(n, start+chunk)
        r = np.exp(subcentres(grid.logs[start:end+1], steps))
        q = np.hypot(scale, r)
        u = scale/q
        deflection = 1.-np.outer(r/q*np.sqrt(1.-(r/MODEL_DIAMETER)**2), cos)
        cube = deflection**3
        for j, e in enumerate(ECCENTRICITIES):
            long = (1.-u)*(e/(1.-e))
            finite = long*u
            extra = np.stack([np.zeros((end-start, m)), log_term(finite, deflection, steps),
                              log_term(long, deflection, steps)], axis=-1)
            for k, unresolved in enumerate(context.upwind_variance):
                common = log_term(finite*(unresolved/8.), cube, steps)
                full = common[:, :, None]+extra
                values[start:end, :, :, 1+16*j+k] = np.roll(full, k*(m//16), axis=1)
    return values.reshape(n, m, -1)


def allowances(grid, name, ring_mass, scale, context, radius):
    """Return two triangle-inequality allowances for the numerical cell means."""
    require(ring_mass.shape == (grid.rings,) and np.all(ring_mass > 0.), "Nonpositive ring mass")
    require((RANGE[1]/MODEL_DIAMETER)**2 < .42, "Outside derivative bounds")
    radial = 3.+np.outer(np.exp(grid.logs[1:]), ALPHA*(2.+8.*ECC))
    count = term_counts(context).reshape(len(SCALES), -1)[SCALES.index(scale), DILUTION]
    error = (truth_error(name, grid)[:, None]+grid.error(radial, 0., BASE_STEPS)
             +grid.error(500., 147., MODEL_STEPS)*count)
    field_error = np.sqrt(ring_mass @ (error*error))
    column_squares = 17*len(BANDS)*grid.error(750., 0., BASIS_STEPS)**2
    if context.support:
        column_squares += 6*grid.error(64., 0., BASIS_STEPS)**2
    return field_error, float(radius*np.sqrt(ring_mass.sum()*column_squares))
