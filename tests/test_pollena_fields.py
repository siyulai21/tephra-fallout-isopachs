"""Manufactured limits and checks for the Pollena geographic comparison."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import norm

from benchmarks.pollena_fields import combine, cumulative, offset, phases, processes, score


XY = np.array([[6., 8.], [12., 16.]])


def test_observations_and_tangent():
    m = np.linspace(-2., 2., 7)
    z = m[::-1]
    totals = []
    for law in ("joint", "fractions"):
        main, ash, total = [offset(law, m, z, k)[0] for k in (1, -1, 0)]
        np.testing.assert_allclose(np.logaddexp(main, ash), total, atol=1e-14)
        np.testing.assert_allclose(main-ash, z, atol=1e-14)
        totals.append(total)
        for k in (1, -1, 0):
            plus, minus = [offset(law, m, z+delta, k)[0] for delta in (1e-5, -1e-5)]
            np.testing.assert_allclose((plus-minus)/2e-5, offset(law, m, z, k)[1], atol=1e-9)
            np.testing.assert_allclose(offset("joint", m, m, k), offset("fractions", m, m, k),
                                       atol=1e-14)
    assert np.all(totals[0] >= totals[1]-1e-14)


@pytest.mark.parametrize("law", ["joint", "fractions"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_ash_quadrature(law, sign):
    (mu, ku), (m, kz) = processes(XY, sign)
    y = np.log(7.)

    def density(z):
        fraction = expit(m[0])
        log_ash = (np.log1p(-fraction) - fraction*(z-m[0]) if law == "joint"
                   else -np.logaddexp(0., z))
        return norm.pdf(z, m[0], np.sqrt(kz[0, 0])) * norm.pdf(y-log_ash, mu[0], np.sqrt(ku[0, 0]))

    evidence = quad(density, -20., 20., epsabs=1e-12)[0]
    moment = quad(lambda z: z*density(z), -20., 20., epsabs=1e-12)[0]/evidence
    expectation = m[1] + kz[1, 0]/kz[0, 0]*(moment-m[0])
    f = phases(XY, law, sign, 1., np.array([y]), np.array([-1]), None, 2024, 14)
    assert abs(f.evidence-np.log(evidence)) < 1e-4
    assert abs((f.weight @ f.ratio)[0]-expectation) < 2e-4


def test_exact_total_and_assignment_mixture():
    y = np.log([40.])
    u, k = processes(XY)[0]
    exact = u[1] + k[1, 0]/k[0, 0]*(y-u[0])
    forecasts = [phases(XY, "fractions", s, 1., y, np.array([0]), None, 472, 13) for s in (-1, 1)]
    f, p = combine(*forecasts)
    assert abs(p-.5) < 1e-12
    assert abs(f.evidence-norm.logpdf(y[0], u[0], np.sqrt(k[0, 0]))) < 1e-12
    np.testing.assert_allclose(f.weight @ f.total, exact, atol=2e-4)
    pair, _ = combine(*(phases(XY, "fractions", s, 1., y, np.array([0]), np.log([4.]), 472, 13)
                        for s in (-1, 1)))
    np.testing.assert_allclose(pair.weight @ pair.total, exact, atol=2e-4)


def test_threshold_gaussian_and_empirical_score():
    u, k = processes(XY)[0]
    f = cumulative(XY, u[:1], np.array([True]), 472, 14)
    exact = u[1] + k[1, 0]/np.sqrt(k[0, 0])*np.sqrt(2./np.pi)
    np.testing.assert_allclose(f.weight @ f.total, exact, atol=2e-4)
    x, w = np.array([4., 1., 3.]), np.array([.1, .5, .4])
    expected = w @ abs(x-2.) - .5*w @ abs(x[:, None]-x) @ w
    assert abs(score(x, w, 2.)["crps"]-expected) < 1e-12
