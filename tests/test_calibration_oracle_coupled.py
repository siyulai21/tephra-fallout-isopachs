"""Small direct controls for the coupled continuous lower witness."""

import numpy as np
import pytest

from src.empirical_isopach.models.wrapped_angular.geometry import basis, transported_mean
from benchmarks.wrapped_angular import calibration_oracle_coupled_fit as fit
from benchmarks.wrapped_angular import calibration_oracle_coupled_grid as cg
from benchmarks.wrapped_angular.calibration_design import EARTH, FIELDS, SEEDS, layout, polar
from benchmarks.wrapped_angular.calibration_oracle import norm_limit
from benchmarks.wrapped_angular.calibration_oracle_cells import cell_truth, density_floor, subcentres
from benchmarks.wrapped_angular.calibration_oracle_coupled_checks import check_formula, formulas_ok
from benchmarks.wrapped_angular.calibration_oracle_dilution import harmonics, model_chunk
from benchmarks.wrapped_angular.calibration_representation import geometry


def example():
    orientation, xy, *_ = layout(SEEDS[0])
    return orientation, geometry(xy)


def test_control_solutions_have_active_and_interior_minima():
    table = fit.manufactured()
    assert all(x["passed"] for x in table)
    assert [x["continuous"] for x in table] == [1.25, 0.]
    assert table[0]["discrete"] < table[0]["continuous"]


def test_singular_design_with_arbitrary_multiplier_and_null_column():
    d = np.array([[1., -1., 0.], [1., 1., 0.], [0., 0., 0.]])
    x = np.array([[10., 0., 0.], [10., 0., 0.], [3., 4., 0.]])
    result = fit.solve(d.T @ d, d.T @ x, (x*x).sum(axis=0), 2.)
    assert fit.checked(result.diagnostics, 2.)
    np.testing.assert_allclose(result.low, [np.sqrt(2.*8.**2+3.**2), 4., 0.])
    np.testing.assert_allclose(result.high, result.low, atol=1.e-9)
    assert not fit.checked(dict(result.diagnostics, smallest_eigenvalue=-1.), 2.)
    assert not fit.checked(dict(result.diagnostics, worst_gap=.1), 2.)


def test_independent_formulas():
    orientation, contexts = example()
    assert formulas_ok(check_formula(orientation, contexts))


def test_nested_mass_partitions_without_renormalization():
    _, contexts = example()
    low, high = (cg.Grid(n, m).outer(contexts[0].inner_radius_km) for n, m in cg.PARTITIONS)
    assert 0 < high.start <= 2*low.start and low.start > 0
    for name in FIELDS:
        large = density_floor(name, low)
        small = density_floor(name, high)
        matched = small[2*low.start-high.start:].reshape(low.rings, 2, low.bearings, 2)
        assert np.all(matched >= (1.-1.e-12)*large[:, None, :, None])
        for cells, density in ((low, large), (high, small)):
            fractions = cells.mass(name)
            inner, retained, outer = (fractions[k+"_fraction"] for k in ("inner", "annulus", "outer"))
            assert 0. < inner < 1. and 0. < outer < 1. and inner+retained+outer == pytest.approx(1.)
            assert 0. < density.sum()*cells.b*cells.h < retained < 1.


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_batched_averages_and_objective_against_dense_rows(mode):
    orientation, contexts = example()
    context = contexts[mode]
    grid = cg.Grid(8, 32).outer(context.inner_radius_km)
    n, m = grid.rings, grid.bearings
    steps, scale, power = 3, 12., 2.
    correction = cg.corrections(grid, orientation, scale, context, steps, chunk=2)
    earlier = model_chunk(grid, orientation, context, 0, n, steps)
    np.testing.assert_allclose(correction, earlier[:, :, 147:294], rtol=1.e-13, atol=1.e-13)
    scalar = cg.coefficients(grid, scale, context.mode, steps)
    angular = cg.angular(grid, orientation)
    design = cg.radial_basis(grid, scale, power, context, steps)

    # Model logs are sampled before either averaging operation. The code uses
    # exact angular averages for the basis and the scalar part of the mean.
    r = np.exp(subcentres(grid.logs, steps))
    a = orientation+subcentres(grid.angles, steps)
    nodes = polar(np.repeat(r, len(a)), np.tile(a, len(r)))
    raw = basis(nodes, EARTH.axis_scale, scale, 2., power, "wrapped", context)
    direct = raw.reshape(n, steps, m, steps, -1).mean(axis=(1, 3))
    order = (design.harmonic+1)//2
    np.testing.assert_allclose(direct*np.sinc(order/(m*steps)), design.rows(angular), atol=1.e-12)
    midpoint = harmonics(a, 1).reshape(m, steps, 3).mean(axis=1)
    raw = transported_mean(nodes, EARTH.axis_scale, scale, context)
    direct = raw.T.reshape(n, steps, m, steps, -1).mean(axis=(1, 3))
    np.testing.assert_allclose(midpoint @ scalar+correction[:, :, cg.DILUTION], direct, atol=1.e-10)

    truth = cell_truth("fork", grid, steps=3)
    moments = fit.products(truth.weights, angular, truth.means, correction)
    first, square = moments.subtract_low_modes(scalar)
    gram = moments.gram(design)
    right = fit.right_side(design, first)
    root = np.sqrt(truth.weights[:, :, None])
    d = (root*design.rows(angular)).reshape(n*m, -1)
    means = angular[:, :3] @ scalar+correction[:, :, cg.DILUTION]
    x = (root*(truth.means[:, :, None]-means)).reshape(n*m, -1)
    np.testing.assert_allclose(gram, d.T @ d, atol=1.e-12)
    np.testing.assert_allclose(right, d.T @ x, atol=1.e-11)
    np.testing.assert_allclose(square, (x*x).sum(axis=0), atol=1.e-10)
    radius = norm_limit(len(right))
    solution = fit.solve(gram, right, square, radius)
    assert fit.checked(solution.diagnostics, radius)
    field, residual = cg.allowances(grid, "fork", truth.weights.sum(axis=1), scale, context, radius)
    assert residual > 0. and field.shape == (882,) and np.min(field) > 0.
    for j in (0, 133, 497, 880, int(solution.low.argmin())):
        check = fit.dense(truth.weights, angular, truth.means, design, scalar[:, :, j],
                          correction[:, :, cg.DILUTION[j]], solution.vectors[:, j], radius)
        np.testing.assert_allclose(check, [solution.low[j], solution.high[j]], atol=1.e-8, rtol=0.)
