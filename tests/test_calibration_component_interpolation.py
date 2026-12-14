"""Numerical controls for the continuous log-convex interpolation argument."""

from fractions import Fraction
from math import exp, log

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_component_interpolation as study


def probability(u):
    centres = np.array([.05, .37, .69])
    weights = np.exp(-12.5*(centres-u)**2)
    return weights.sum(), (weights@np.array([.01, .95, .01]))/weights.sum()


def test_interior_maximum_larger_than_every_observed_grid_node():
    u = np.linspace(0., 1., 5)
    z, p = np.array([probability(x) for x in u]).T
    grid = study.ordinates(np.tile(np.log(z)[:, None], (1, 2)), np.tile(p[:, None], (1, 2)),
                           bound=25., length=1.)
    assert probability(.37)[1] > p.max()+.05
    for i in range(4):
        row = study.cell(grid, i)
        for value in np.linspace(u[i], u[i+1], 101):
            assert row["lower"] <= probability(value)[1] <= row["upper"]


def test_constant_probabilities_and_no_infinite_products():
    z = np.tile(np.arange(5.)[:, None], (1, 2))
    for p in (0., .02, .4, .99, 1.):
        bracket = (max(0., p-1.e-7), min(1., p+1.e-7))
        grid = study.ordinates(z, np.tile(bracket, (5, 1)), bound=0.)
        for i in range(4):
            row = study.cell(grid, i)
            assert row["lower"] <= p <= row["upper"]
            assert row["upper"]-row["lower"] <= 1.e-6
    vacant = study.ordinates(z, np.tile((0., 1.), (5, 1)), bound=0.)
    for i in range(4):
        row = study.cell(vacant, i)
        assert (row["lower"], row["upper"], row["status"]) == (0., 1., "open")


def test_nearly_parallel_lines_and_opposite_slopes():
    d = Fraction(1, 10**80)
    assert study.peak([(-2*d, 3*d), (2*d, -3*d)]) == 0.
    assert study.peak([(1, 1), (1, 1)]) == 1.
    assert study.peak([(3, -1)]) == 3.
    assert study.peak([]) == np.inf
    a, b = (Fraction(-7), Fraction(1)), (Fraction(1), Fraction(-5))
    minimum = study.logsum_minimum(a, b)
    t = (8+log(6/8))/14
    assert 0. < t < 1.
    assert abs(minimum-log(exp(-7+8*t)+exp(1-6*t))) < 1.e-14


def test_inconsistent_laws_and_invalid_ranges_fail_closed():
    z, p = np.zeros((3, 2)), np.tile((.2, .2), (3, 1))
    p[1] = .9
    with pytest.raises(ValueError, match="secant"):
        study.cell(study.ordinates(z, p, bound=0.), 0)
    with pytest.raises(ValueError):
        study.ordinates(z[:2], p[:2])
    with pytest.raises(ValueError):
        study.status(.99, .1)
    assert study.status(.01, .025) == study.status(.975, .99) == "open"


def test_common_intercept_bound_and_all_cells():
    n = 131
    k = .045*np.eye(n)+16.
    z = np.arange(n) < 25
    actual = z@np.linalg.solve(k, z)
    assert abs(actual-study.CURVATURE) < 1.e-8 and study.CURVATURE < study.BROAD
    assert [study.node(i) for i in study.DIRECT] == [0., log(2), log(4)]
    v = np.arange(study.NODES)*log(4)/64
    lz = -.5*actual*(v-.2)**2
    answer, cells = study.continuous(np.tile(lz[:, None], (1, 2)),
                                     np.tile((.012, .013), (study.NODES, 1)))
    assert len(cells) == 64 and answer["status"] == "high"
    assert answer["lower"] <= .012 < .013 <= answer["upper"]


def test_open_decision_retains_one_sided_implication():
    z = np.zeros((65, 2))
    p = np.tile([0., .01], (65, 1))
    summary, cells = study.continuous(z, p, bound=0.)
    assert summary["missing"] == 64
    assert summary["implication"] == "high" and summary["status"] == "open"
    assert all(a["n_terms"] == 0 and a["m_terms"] > 0 and a["upper"] < .025 for a in cells)
    assert study.status(*p[0]) == "high"
    z[3, 0] = -np.inf
    summary, cells = study.continuous(z, p)
    assert summary["reason"] == "evidence" and summary["implication"] == "open"
    assert all(a["upper"] == 1. and a["lower"] == 0. for a in cells)
