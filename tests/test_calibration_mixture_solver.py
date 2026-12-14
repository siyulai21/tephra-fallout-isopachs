"""Manufactured mixtures with no dependence on registered forecasts or layouts."""

from decimal import Decimal
from fractions import Fraction
from math import exp, fsum
from time import process_time

import numpy as np
import pytest

from benchmarks.wrapped_angular.calibration_mixture_bounds import Problem, primal, volume, witness
from benchmarks.wrapped_angular.calibration_mixture_solver import factors, ratestring, solve


def manufactured(radii, constituents, tolerance, longest):
    observed = [format(fsum(w*exp(-r*float(beta)) for beta, w in constituents), ".14g") for r in radii]
    return Problem.parse(radii, observed, tolerance, longest)


def test_start_and_end_rates_round_inward():
    p = Problem.parse((5, 37), ("1", ".1"), ".05", 300)
    for b in p.domain:
        assert Fraction(ratestring(p, float(b))) == b
    rates = np.r_[0., np.geomspace(1.e-12, 1./3., 100)]
    expected = [float(volume(Fraction(repr(float(beta))))[0]) if beta < 1./3.
                else float(volume(Fraction(1, 3))[0]) for beta in rates]
    np.testing.assert_allclose(factors(rates), expected, rtol=1.e-12)


@pytest.mark.parametrize("atoms,tolerance,longest", [
    ([(Fraction(0), 2)], ".01", 0),
    ([(Fraction(1, 47), 26)], ".005", 300),
    ([(Fraction(1, 47), 26), (Fraction(1, 1079), .02)], ".005", 0),
    ([(Fraction(1, 47), 26), (Fraction(1, 1079), .02)], ".2", 10000),
    ([(Fraction(1, 37), 500), (Fraction(1, 60), 310), (Fraction(1, 235), 32)], ".005", 3000),
])
def test_primal_dual_interval_for_manufactured_mixtures(atoms, tolerance, longest):
    p = manufactured((3, 7, 15, 29, 75, 157, 310, 622), atoms, tolerance, longest)
    example = primal(p, [(str(rate), str(w)) for rate, w in atoms])
    assert example["feasible"]
    start = process_time()
    result = solve(p)
    counts = [(block["status"], len(block["history"])) for block in result]
    print("Toy duration", round(process_time()-start, 4), "CPU s,", counts)
    assert [row["status"] for row in result] == ["complete", "complete"]
    for row in result:
        last = row["history"][-1]
        assert last["support"] == primal(p, last["atoms"])
        proposal = last["proposal"]
        assert proposal["check"] == witness(p, row["direction"], proposal["coefficients"])
        assert last["bracket"]["passed"]
    low = result[0]["history"][-1]["bracket"]
    high = result[1]["history"][-1]["bracket"]
    assert Decimal(low["lower"]) <= Decimal(example["volume_low"])
    assert Decimal(high["upper"]) >= Decimal(example["volume_high"])
    if len(atoms) == 1 and atoms[0][0] == 0:
        # The largest volume for near-constant means cannot exceed a uniform upper
        # by a detectable amount in this test. The constant field at the upper is feasible.
        upper_constant = float(example["volume_low"])*(1.+float(tolerance))
        assert float(high["upper"]) >= upper_constant-1.e-10
        assert float(high["upper"])/upper_constant <= 1.0001


@pytest.mark.parametrize("observed", [("2", "4", "7"), ("6", "5", "1"), ("8", "8", "8")])
def test_incompatible_means_require_a_continuous_separating_witness(observed):
    p = Problem.parse((1, 5, 9), observed, ".001", 300)
    result = solve(p)
    assert len(result) == 1 and result[0]["status"] == "excluded"
    last = result[0]["history"][-1]
    assert last["kind"] == "exclude" and not last["support"]["feasible"]
    proposal = last["proposal"]
    assert proposal["check"] == witness(p, "exclude", proposal["coefficients"])
    assert proposal["check"]["status"] == "verified"
    assert Decimal(proposal["check"]["objective"]) > 0.
