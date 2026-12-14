"""Analytic and finite-difference checks before replaying the post hoc location test."""

from fractions import Fraction
from math import pi
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_kostenki_derivative as d
from benchmarks.wrapped_angular import calibration_kostenki_derivative_report as report


def fixture():
    return d.geo.Continuation("crosswind-polar", 7., (.3,)*16)


def test_rational_constants_and_domain():
    controls = d.scalar_checks()
    assert [Fraction(r["reference_moment"]) for r in controls] == [Fraction(108, 85), Fraction(1764, 2689)]
    assert all(float(r["heat_moment"]) < 1.3 for r in controls)
    for radius in (2224., 2225., 2227., 2228.):
        with pytest.raises(ValueError):
            d.geometry_check(radius, fixture())
    for amplitude in (.5, 1.5, 2.5):
        with pytest.raises(ValueError):
            d.limit(2226., amplitude)
    d.geometry_check(2226., fixture())


def test_all_matched_harmonic_pairs_are_required_for_the_orthogonality_argument():
    radial, transverse = d.derivatives(2226., pi/4., 12., 2., 1.)
    assert abs(radial@transverse) < 1.e-20
    # Remove the order-one cosine columns and keep their sine partners.
    cut = np.ones(120, dtype=bool)
    cut[8:15] = False
    corr = (radial[cut]@transverse[cut])/(np.linalg.norm(radial[cut])*np.linalg.norm(transverse[cut]))
    assert abs(corr) > 1.e-4


def test_cartesian_finite_differences_on_synthetic_chart():
    rows = list(d.validate(2226., 1.002, fixture()))
    assert len(rows) == 384
    assert max(abs(r["cosine"]) for r in rows) < 1.e-12
    assert all(r["norm"] <= r["upper"]+1.e-10 for r in rows)
    assert max(max(r["radial_error"], r["transverse_error"]) for r in rows) < 1.e-8
    assert all(0. < d.limit(2226., a) < d.disk.basis_change(2226.) for a in (1., 2.))


def test_local_process_not_dropped_and_guards_preserved():
    r = 2226.
    law = SimpleNamespace(sd=np.array([.8, .8, .8]))
    vectors = dict(amplitude=np.full(3, 2.), scale=np.full(3, 12.), power=np.ones(3),
                   fraction=np.array([0., .5, .5]), length=np.full(3, 3.), noise=np.full(3, .9),
                   shape=np.zeros(3, int), beta_norm=np.ones(3), basis_residual=np.ones(3),
                   distance_alpha=np.zeros((3, 4)), distance_lambda=np.zeros((3, 4)))
    vectors["distance_alpha"][2, 3] = .08
    vectors["distance_lambda"][2, 3] = .025
    previous = {k: np.ones(3) for k in ("D", "d2", "L", "H")}
    step, new = d.improve(r, vectors, law, previous)
    assert new["d2"][0] == step[0]**2 < new["d2"][1] == new["d2"][2]
    assert new["L"][0] == new["H"][0]
    assert new["L"][1] > new["H"][1] and new["H"][2] > new["H"][1]
    assert abs(new["D"][2]-new["D"][0]-.5*.9**2*.08) < 1.e-12
    with pytest.raises(ValueError, match="nested"):
        d.improve(r, vectors, law, dict(previous, D=np.zeros(3)))
    with pytest.raises(ValueError, match="slopes"):
        d.improve(r, vectors, SimpleNamespace(sd=np.full(3, 1.e-5)), previous)


def test_strict_cutoff_and_nesting():
    old = dict(minus_left=0., minus_right=.0001, plus_left=.026, plus_right=.0261,
               minimum_survival=0., maximum_survival=.026100001)
    row = dict(old, plus_left=.0249, plus_right=.024999999, maximum_survival=.025)
    assert report.consistency(row, old) == "unresolved"
    assert report.consistency(dict(row, maximum_survival=.0249999999), old) == "high"
    with pytest.raises(ValueError, match="expansion"):
        report.consistency(dict(row, plus_right=.027), old)
