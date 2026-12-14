"""Independent evaluation of the largest terms in the tilted event calculation."""
import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks.wrapped_angular.enco_tilt_check import direct, original_box


@pytest.mark.parametrize("lo,hi", [(-np.inf, .3), (-.8, .4)])
@pytest.mark.parametrize("w", [.7, -.25])
def test_untilted_integral_over_a_fixed_box_equals_shifted_probability(lo, hi, w):
    # U = mu + Z, the centre projection is c Z, and the true sector mean
    # is m + w Z + s W for independent standard normals Z and W.
    mu, m, c, s = .7, -1., .47, .3
    value = np.array([mu, 0., m])
    transform = np.array([[1., 0.], [c, 0.], [w, s]])
    lo, hi = np.array([lo]), np.array([hi])
    centre, half = original_box(np.array([mu+c]), np.eye(1), lo, hi)
    jensen, integral = direct(value, transform @ transform.T, lo, hi, 32)
    x = centre[0]-mu-w
    h = half[0]
    base = m+.5*(w*w+s*s)
    exact = base+np.log(ndtr(x+h)-ndtr(x-h))
    bound = base+np.log(2.*h/np.sqrt(2.*np.pi))-.5*(x*x+h*h/3.)
    assert jensen <= integral
    assert integral == pytest.approx(exact, abs=1.e-12)
    assert jensen == pytest.approx(bound, abs=1.e-12)


def test_no_event_and_high_dimensional_jensen_only():
    # X is independent of all events. For a symmetric unit box at zero
    # its Jensen penalty is additive and has a simple exact expression.
    for k in (0, 8):
        jensen, direct_value = direct(np.zeros(k+2), np.eye(k+2), -np.ones(k), np.ones(k), 16)
        expected = .5+k*(np.log(2./np.sqrt(2.*np.pi))-1./6.)
        assert jensen == pytest.approx(expected, abs=1.e-12)
        if k:
            assert direct_value is None
        else:
            assert direct_value == pytest.approx(.5)
