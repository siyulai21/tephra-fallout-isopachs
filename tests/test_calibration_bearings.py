"""Controls for worst-case volume guarantees from regular and irregular angles."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as Q
from math import exp, expm1, pi

import numpy as np
import pytest
from scipy.integrate import quad

from benchmarks.wrapped_angular import calibration_bearings as study
from benchmarks.wrapped_angular import calibration_ring_checks as replay
from benchmarks.wrapped_angular import calibration_ring_search as search
from benchmarks.wrapped_angular.calibration_minimax import Survey, order


TOY = Survey("toy", (1, 3), 300, Q(1, 20), Q(1, 200))
PAIR = dict(smaller=[["1/300", "10"]], larger=[["1/300", "10.1"]])
ESTIMATOR = dict(x=["20", "0"], z=["0", "1"], t="100000")


def integrated_sites(angles, gamma):
    """Direct positive quadrature in the two halves of each positive gap."""
    nodes = sorted(angles)
    total = 0.
    for a, b in zip(nodes, nodes[1:]+[2*pi+nodes[0]], strict=True):
        mid = (a+b)/2
        for first, last in ((a, mid), (mid, b)):
            total += quad(lambda t: exp(gamma*min(t-a, b-t)), first, last, epsabs=1.e-13)[0]
    return total/(2*pi)


@pytest.mark.parametrize("m,slope", [(1, 6), (5, 1), (12, 3), (8, 0)])
def test_equal_angular_cells_and_single_site(m, slope):
    angles = np.arange(m)*(2*pi/m)
    limits = study.cones(m, slope)
    p = integrated_sites(angles, slope)
    q = integrated_sites(angles, -slope)
    for actual, a, b in ((p, limits.p_low, limits.p_high), (q, limits.q_low, limits.q_high)):
        assert float(a) == pytest.approx(actual, rel=5.e-13)
        assert a <= b <= a*(1+Q(1, 10**70))
    assert p/q == pytest.approx(exp(pi*slope/m), rel=5.e-13)
    if m == 1:
        assert p > 1.e6 and exp(slope*0) == 1.  # One point need not be an angular mean.


@pytest.mark.parametrize("angles", [[0, 0, pi], [0, 0, 0, 0], [.42, 1.1, 2.1, 3.9, 6.]])
def test_unequal_or_repeated_bearings(angles):
    slope = 2
    spacing = np.diff([*angles, 2*pi+angles[0]])
    uniform = study.cones(len(angles), slope)
    for gamma in (slope, -slope):
        exact = sum(expm1(gamma*d/2) for d in spacing)/(pi*gamma)
        assert exact == pytest.approx(integrated_sites(angles, gamma), rel=1.e-12)
        if gamma > 0:
            assert exact > float(uniform.p_high)
        else:
            assert exact < float(uniform.q_low)


def test_normalized_interpolation_keeps_angular_lipschitz_constant_and_mean():
    slope = 3
    angles = np.linspace(0., 2*pi, 257, endpoint=False)
    profiles = []
    for gamma, sites in ((slope, [0., .7, 3.]), (-slope, [.3, 2., 5.])):
        d = np.min([abs((angles-v+pi) % (2*pi)-pi) for v in sites], axis=0)
        profiles.append(np.exp(gamma*d)/integrated_sites(sites, gamma))
    distance = abs((angles[:, None]-angles[None, :]+pi) % (2*pi)-pi)
    endpoints = [np.ones_like(angles), *profiles, np.ones_like(angles)]
    for start, end in zip(endpoints[:-1], endpoints[1:], strict=True):
        assert np.allclose(start*1+end*0, start)
        for t in np.linspace(0., 1., 11):
            values = (1-t)*start+t*end
            assert np.mean(values) == pytest.approx(1., abs=1.e-3)
            log = np.log(values)
            assert np.max(abs(log[:, None]-log[None, :])-slope*distance) <= 1.e-12


@pytest.mark.parametrize("k", [0, 1])
def test_shared_sensor_transcript_and_modified_estimator(k):
    design = study.PointDesign(TOY, 4, k)
    shared = study.construct(design, PAIR)
    record = dict(design=design.definition(), examples=shared, estimator=ESTIMATOR)
    checks = study.audit(design, record)
    assert Q(checks["ratio_lower"]) > 1 and Q(checks["ratio_upper"]) >= 100000
    assert design.relaxed().rho >= TOY.rho
    if not k:
        assert design.relaxed() == TOY
        for limits in shared["larger_sites"]:
            assert limits["lower"] == limits["upper"]
    bad = deepcopy(shared)
    bad["reports"][0] = "0"
    with pytest.raises(ArithmeticError, match="site error"):
        study.support(design, bad)


def test_zero_measurements_can_be_valid_for_positive_site_heights():
    design = study.PointDesign(replace(TOY, absolute=Q(20)), 6, 2)
    pair = study.construct(design, PAIR)
    y = [Q(0), Q(0)]
    pair["reports"] = ["0", "0"]
    for key in ("smaller", "larger"):
        values = study.law(design.survey, pair[key])[1]
        pair[key+"_sites"] = study.heights(design, values, y)
    assert study.support(design, pair)[0] > 1


def test_registered_nesting_requires_isotropy_for_different_counts():
    cases = study.roster()
    assert len(cases) == 48
    a, b = (cases[f"n{n}-k0-L300-a0"] for n in (8, 6))
    assert study.nested(a, b) and not study.nested(b, a)
    assert not study.nested(replace(a, slope=3), replace(b, slope=3))
    with pytest.raises(ArithmeticError, match="Contradictory"):
        order(dict(ratio_lower="2"), dict(ratio_upper="1.9"))


def test_manufactured_remote_grid_search_and_physical_pair():
    design = study.PointDesign(Survey("toy", (4, 32, 100, 512), 300, Q(1, 20), Q(1, 200)), 8, 2)
    raw = search.search(design.relaxed())
    assert replay.history(design.relaxed(), raw) == []
    raw["design"] = design.definition()
    raw["examples"] = study.construct(design, raw["examples"])
    assert study.audit(design, raw)["target"]
