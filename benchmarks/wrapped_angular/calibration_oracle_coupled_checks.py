"""Independent formula and weighted-cell checks for the continuous coefficient-ball study."""

from types import SimpleNamespace

import numpy as np

from src.empirical_isopach.models.wrapped_angular.geometry import SCALES, basis, transported_mean
from .calibration_design import EARTH, FIELDS, polar, true_log_cm
from .calibration_oracle_cells import density, from_density
from .calibration_oracle_coupled_grid import (
    DILUTION, HARMONICS, angles, coefficients, corrections, radial_basis,
)
from .calibration_oracle_dilution import harmonics
from .calibration_representation import POWERS

RINGS = (8., 30., 300., 900., 4096., 8192.)


def check_formula(orientation, contexts):
    """One radial and angular node per test cell, evaluated with independent model source."""
    means = np.zeros((len(contexts), len(SCALES)))
    bases = np.zeros((len(POWERS), len(SCALES)))
    truths = np.zeros(len(FIELDS))
    for radius in RINGS:
        grid = SimpleNamespace(rings=1, bearings=48, angles=np.linspace(0., 2.*np.pi, 49),
                               logs=np.log(radius)+np.array([-.01, .01]))
        theta = angles(grid, orientation)
        points = polar(radius, theta)
        directions = harmonics(theta, HARMONICS)
        for i, name in enumerate(FIELDS):
            exact = true_log_cm(name, points, orientation)
            radii = np.array([radius])
            other = from_density(name, density(name, radii, theta-orientation), radii)
            truths[i] = max(truths[i], np.abs(exact-other[0]).max())
        for j, scale in enumerate(SCALES):
            dilution = corrections(grid, orientation, scale, contexts[0], steps=1)[0][:, DILUTION]
            for i, context in enumerate(contexts):
                exact = transported_mean(points, EARTH.axis_scale, scale, context)
                low = coefficients(grid, scale, context.mode, steps=1)
                other = directions[:, :3] @ low[0]+dilution
                means[i, j] = max(means[i, j], np.abs(exact.T-other).max())
            for k, power in enumerate(POWERS):
                grouped = radial_basis(grid, scale, power, contexts[0], steps=1)
                other = grouped.rows(directions)[0]
                for context in contexts:
                    exact = basis(points, EARTH.axis_scale, scale, 2., power, "wrapped", context)
                    bases[k, j] = max(bases[k, j], np.abs(exact-other).max())
    return dict(transport=means.tolist(), basis=bases.tolist(), truth=truths.tolist())


def formulas_ok(errors):
    return bool(np.max(errors["transport"]) <= 1.e-8 and np.max(errors["basis"]) <= 1.e-10
                and np.max(errors["truth"]) <= 1.e-10)
