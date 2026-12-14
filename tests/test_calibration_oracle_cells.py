"""Continuum controls on annular density, omitted harmonics and additive polar dilution."""

import numpy as np
import pytest

from src.empirical_isopach.models.wrapped_angular.geometry import Continuation
from benchmarks.wrapped_angular.calibration_design import EARTH, FIELDS, MODES
from benchmarks.wrapped_angular.calibration_oracle_cells import (
    Cells, cell_truth, cosine_floor, density_floor,
)
from benchmarks.wrapped_angular.calibration_oracle_dilution import (
    MODEL_DIAMETER, formula_checks, harmonics, manufactured, model_chunk, model_error,
    projection, term_counts,
)


def test_cosine_minimum_checks_the_entire_seam_crossing_interval():
    center = np.array([0., np.pi-.1, -np.pi-.1, 2.*np.pi-.5, 13.*np.pi+.16])
    expected = [np.cos(.2), -1., -1., np.cos(.7), -1.]
    np.testing.assert_allclose(cosine_floor(center, .2), expected, atol=1.e-14)


@pytest.mark.parametrize("shape", FIELDS)
def test_nested_cell_density_floors_and_midpoint_allowances(shape):
    grid = Cells(8, 32)
    coarse = density_floor(shape, grid)
    fine = density_floor(shape, Cells(16, 64)).reshape(8, 2, 32, 2)
    assert np.all(fine.min(axis=(1, 3)) >= coarse*(1.-1.e-13))
    low = cell_truth(shape, grid, steps=4)
    high = cell_truth(shape, grid, steps=20, chunk=5)
    assert 0. < low.weights.sum() < 1. and max(low.node_ratio, high.node_ratio) <= 1.+1.e-12
    assert (np.abs(low.means-high.means) <= (low.error+high.error)[:, None]).all()


def contexts():
    # A deliberately nonuniform bearing dependence including both endpoint values.
    return [Continuation(mode, 4., tuple(np.linspace(0., 1., 16)), .1) for mode in MODES]


def test_constant_and_dipole_drop_out_only_after_common_cubic_in_both_extra_blocks():
    assert EARTH.rho_max != MODEL_DIAMETER
    check = formula_checks(-1.19, contexts())
    assert max(check["truth"]) < 1.e-10 and np.max(check["mean"]) < 1.e-8
    counts = term_counts(contexts()[0]).reshape(4, 3, 49)
    np.testing.assert_array_equal(counts[:, :, 0], 0)
    np.testing.assert_array_equal(counts[0, :, 1], [0, 1, 1])
    np.testing.assert_array_equal(counts[0, :, 2], [1, 2, 2])


def test_each_template_error_budget_includes_every_nonzero_logarithm():
    grid = Cells(8, 32)
    model = contexts()[0]
    low = model_chunk(grid, 2.69, model, 2, 5, steps=3)
    high = model_chunk(grid, 2.69, model, 2, 5, steps=12)
    assert (np.abs(low-high) <= model_error(grid, model, 3)+model_error(grid, model, 12)).all()
    expected = grid.error(200., 147., 3)
    np.testing.assert_allclose(model_error(grid, model, 3).reshape(4, 3, 49)[0, :, 2],
                               [expected, 2.*expected, 2.*expected])


def test_ninth_harmonic_has_known_continuum_and_cell_projection_optima():
    checks = manufactured()
    assert [r["order"] for r in checks] == [3, 8]
    for row in checks:
        assert row["passed"] and row["continuous"] == pytest.approx(1./(4.*np.sqrt(2.)))
        assert row["discrete"] == pytest.approx(row["continuous"]*np.sinc(9./32.))
        assert row["lower"] < row["discrete"] < row["upper"]


def test_gradient_allowance_protects_against_an_inexact_fit(monkeypatch):
    rng = np.random.default_rng(6287)
    weights = rng.uniform(.05, 1., size=(3, 32))
    weights /= weights.sum()
    values = rng.normal(size=(3, 32, 5))
    f = harmonics((np.arange(32)+.5)*2.*np.pi/32, 8)
    optimal = np.zeros(5)
    for x, w in zip(values, weights, strict=True):
        design = f*np.sqrt(w)[:, None]
        target = x*np.sqrt(w)[:, None]
        optimal += np.linalg.lstsq(design, target, rcond=None)[1]
    solve = np.linalg.solve

    def wrong_coefficients(a, b):
        return solve(a, b)+.1

    monkeypatch.setattr(np.linalg, "solve", wrong_coefficients)
    squared, allowance, _ = projection(weights, values, 8)
    assert (squared > optimal+.1).all()
    assert (np.sqrt(squared)-np.sqrt(allowance) < np.sqrt(optimal)).all()
