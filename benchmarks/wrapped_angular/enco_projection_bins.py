"""Upper integrals for the survival of a concave one-coordinate probit.

Use a lower chord of the conditional probit on each bin. The conditional
exceedance is at most the Gaussian survival of that chord throughout.
"""

from functools import lru_cache
from math import erfc, sqrt, exp, pi

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

RADIUS = 6
STEPS = (.25, .125)
TOL = 1.e-8
SQRT_TWO_PI = sqrt(2.*pi)
CURVATURE = exp(-.5)/SQRT_TWO_PI


def nodes(step):
    if step not in STEPS:
        raise ValueError("Unregistered projection spacing")
    return np.linspace(-RADIUS, RADIUS, int(2*RADIUS/step)+1)


@lru_cache(maxsize=len(STEPS))
def bins(step):
    """Normal mass and expected fraction through each fixed-width bin."""
    grid = nodes(step)
    a, b = grid[:-1], grid[1:]
    m = np.where(a >= 0., ndtr(-a)-ndtr(-b), ndtr(b)-ndtr(a))
    moment = (np.exp(-.5*a*a)-np.exp(-.5*b*b))/SQRT_TWO_PI
    outside = 2.*ndtr(-RADIUS)
    if (np.any(m <= 0.) or abs(m.sum()+outside-1.) > 1.e-14
            or np.max(abs(m-m[::-1])) > 1.e-14):
        raise ArithmeticError("Unresolved normal bin mass")
    mean = moment/m
    usable = np.isfinite(mean) & (a <= mean) & (mean <= b)
    result = np.where(usable, (mean-a)/(b-a), .5)
    if np.max(abs(result+result[::-1]-1.)) > 1.e-10:
        raise ArithmeticError("Asymmetric normal bin means")
    for x in m, result, usable:
        x.setflags(write=False)
    return m, result, usable, outside


def chords(left, right, fraction):
    """Upper average on each bin of a piecewise affine probit lower bound.

    Only the mean fraction through the bin is required. In mixed-sign
    bins use the global curvature limit and the squared range bound on
    variance. Even there the larger endpoint survival remains valid.
    """
    a, b, w = np.broadcast_arrays(*[np.asarray(v, float) for v in (left, right, fraction)])
    if (not all(np.isfinite(v).all() for v in (a,b,w))
            or (w < 0.).any() or (w > 1.).any()):
        raise ValueError("Invalid probit or fraction through the bin")
    fa, fb = ndtr(-a), ndtr(-b)
    average = ndtr(-((1.-w)*a+w*b))
    positive = (1.-w)*fa+w*fb
    limit = np.maximum(fa, fb)
    # On opposite signs, the loss allowance already exceeds one at
    # |a-b| >= 6. Clipping its inputs there avoids needless overflow.
    diameter = np.minimum(6., np.abs(a))+np.minimum(6., np.abs(b))
    mixed = average+(CURVATURE/8.)*diameter**2
    rule = np.where((a >= 0.) & (b >= 0.), positive,
                    np.where((a <= 0.) & (b <= 0.), average, mixed))
    return np.minimum(rule, limit)


def upper(z, step):
    """Integrate full bins and include each exterior tail at unit survival."""
    z = np.asarray(z, float)
    mass, fraction, stable, outside = bins(step)
    if z.ndim < 1 or z.shape[-1] != len(mass)+1:
        raise ValueError("Missing or duplicate probit node")
    a, b = z[..., :-1], z[..., 1:]
    expected = np.where(stable, chords(a, b, fraction), ndtr(-np.minimum(a, b)))
    value = expected@mass+outside
    if not np.all((outside <= value) & (value <= 1.+TOL)):
        raise ArithmeticError("Invalid integrated survival")
    return np.minimum(1., value)


def direct(z, step):
    """Independent scalar integration of chord survival, including both tails."""
    z = np.asarray(z, float)
    grid = nodes(step)
    if z.shape != grid.shape or not np.isfinite(z).all():
        raise ValueError("The check requires one finite complete nodal sequence")
    result = erfc(RADIUS/sqrt(2.))
    error = 0.
    for a, b, lo, hi in zip(grid[:-1], grid[1:], z[:-1], z[1:], strict=True):
        def integrand(y):
            p = ((b-y)*lo+(y-a)*hi)/(b-a)
            return .5*erfc(p/sqrt(2.))*exp(-.5*y*y)/SQRT_TWO_PI

        points = []
        for cut in (-10., 0., 10.):
            if min(lo, hi) < cut < max(lo, hi):
                points.append(float(a+(b-a)*(cut-lo)/(hi-lo)))
        control = quad(integrand, a, b, points=sorted(set(points)),
                       epsabs=1.e-13, epsrel=1.e-11, limit=100, full_output=1)
        if len(control) != 3:
            raise ArithmeticError("Scalar chord integration failed")
        result += control[0]
        error += control[1]
    bound = float(upper(z, step))
    if not (0. <= error <= TOL and 0. <= result <= bound+error+TOL):
        raise ArithmeticError("Independent chord integral exceeds its bound")
    return dict(integral=result, error=error, upper=bound, slack=bound-result)

