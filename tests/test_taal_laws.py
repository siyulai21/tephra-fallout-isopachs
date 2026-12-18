"""Known integrals, feasible controls and adverse results for the Taal audit."""
from math import e, inf, log

import numpy as np
import pytest

from benchmarks.taal_laws import (
    FACTOR, Profile, envelope, exponential_segment, interpolate, log_fits, relative, weibull, witness,
)
from benchmarks.taal_volume import HOME, check_or_write, readings, run, tolerance
from benchmarks.taal_plot import figure


def test_units_power_log_limit_and_omitted_core():
    # 1 cm over 1 square kilometre is 10⁻⁵ km³.
    assert exponential_segment(0., 1., 0., 0.) == pytest.approx(1.e-5)
    assert exponential_segment(0., inf, 0., 1.) == pytest.approx(2.e-5)
    for exponent in (2., 2.+1.e-10, 2.-1.e-10):
        power = Profile("power", (0., exponent), 1., e)
        assert power.volume() == pytest.approx(2.e-5)
        assert power.volume(0., 1.) == 0.
        assert power.volume(e) == 0.
        assert power.capped(.01) == pytest.approx(.01*FACTOR*(e*e-1))
        assert power.capped(.5) == pytest.approx(power.integrate(cap=.5))
    assert interpolate(np.array([1., 3.]), np.array([4., 4.])) == pytest.approx(32.e-5)


def test_exact_known_laws_and_cap():
    x = np.array([1., 2., 4., 8., 16., 32., 64.])
    truth = Profile("exponential", (log(20), .2, log(20)-.8, .1, 8.))
    t = np.array([truth.depth(z) for z in x])
    seg, _ = log_fits(x, t)
    np.testing.assert_allclose(seg.params, truth.params)
    assert seg.volume() == pytest.approx(interpolate(x, t)+seg.volume(0., 1.)+seg.volume(64.))
    assert seg.capped(12.) == pytest.approx(seg.integrate(cap=12.))
    assert seg.capped(1.) == pytest.approx(seg.integrate(cap=1.))
    truth = Profile("weibull", (8., 12., .8))
    t = np.array([truth.depth(z) for z in x])
    np.testing.assert_allclose(weibull(x, t).params, truth.params, rtol=1.e-7)
    assert truth.volume() == pytest.approx(2.e-5*8*144/.8)
    assert truth.capped(100.) < truth.volume()
    assert truth.capped(100.) == pytest.approx(truth.integrate(cap=100.))
    with pytest.raises(ValueError, match="Nonmonotone"):
        Profile("weibull", (1., 1., 3.)).capped(1.)


def test_gradient_and_grid_boundary():
    t, a = readings()
    x = np.sqrt(a)
    point = np.log([6., .56])
    _, grad, _ = relative(point, x, t)
    for axis in np.eye(2):
        fwd = relative(point+axis*1.e-6, x, t)[0]
        back = relative(point-axis*1.e-6, x, t)[0]
        assert (fwd-back)/2.e-6 == pytest.approx(grad @ axis, abs=1.e-7)
    fit = weibull(x, t)
    assert fit.params[1] == pytest.approx(5.)
    assert relative(np.log(fit.params[1:]), x, t)[1][0] > 0.


def test_order_and_bounds():
    t, a = readings()
    with pytest.raises(ValueError):
        envelope(a, np.r_[4., t[1:]])  # literal 40 mm
    with pytest.raises(ValueError):
        envelope(a[::-1], t)
    low, high = envelope(a, t)
    assert low == pytest.approx(.029677455)
    assert high == pytest.approx(.117665555)
    for p in [1., 10.]:
        f = witness(a, t, p)
        np.testing.assert_allclose([f(v) for v in a], t)
        assert f(0.) == 100.
        assert f(16901.) == 0.
        assert np.all(np.diff([f(v) for v in np.linspace(0., 16900., 201)]) <= 0.)


def test_necessary_conditions_reject_and_retain_controls():
    t, a = readings()
    for x in [np.sqrt(a), np.sqrt(a.cumsum())]:
        bad = tolerance(x, t)
        assert bad["exclude_exp"] and bad["exclude_power_weibull"]
        assert bad["necessary_tol"] > .11
        assert not tolerance(x, 60.*np.exp(-.05*x), fraction=0.)["exclude_exp"]
        for exact in (100./x**2, 12.*(x/10.)**(-1.)*np.exp(-x/10.)):
            assert not tolerance(x, exact, fraction=0.)["exclude_power_weibull"]
        with pytest.raises(ValueError):
            tolerance(x[:-1], t[:-1])


def test_public_tables_and_opposite_decisions():
    tables = run()
    check_or_write(tables, HOME/"results", write=False)
    assert figure(HOME/"results") == (HOME/"comparison.svg").read_text(encoding="utf-8")
    assert not tables["rounding"].match.any()
    assert len(tables["volumes"]) == 21
    a = tables["alternatives"]
    assert a[a.power == 1].km3.max() < .081
    assert a[a.power == 10].km3.min() > .1
    v = tables["volumes"].set_index(["case", "law"])
    assert v.loc[("direct45", "weibull"), "km3"] == pytest.approx(.09040239)
    assert v.loc[("bands45", "weibull"), "km3"] == pytest.approx(.14148249)
    assert v.loc[("bands45", "weibull"), "capped_km3"] < .078
