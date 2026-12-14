"""Independent quadrature for joint probabilities and manufactured challenges."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import ndtr

from .enco_joint_gaussian import CDF_ERROR, ORDERS, bivariate, defects, evaluate, nodes
from .enco_joint_limits import TOL


def density(t):
    return np.exp(-.5*t*t)/np.sqrt(2.*np.pi)


def condition(x, y, rho):
    """Integrate over the first coordinate, resolving very narrow transitions."""
    if abs(rho) == 1.:
        return (ndtr(min(x, y)) if rho == 1. else max(0., ndtr(x)-ndtr(-y))), 0.
    if x <= -12. or y == -np.inf:
        return 0., ndtr(-12.)
    upper = min(12., x)
    scale = np.sqrt((1.-rho)*(1.+rho))
    points = []
    if rho:
        for z in (-9., -3., 0., 3., 9.):
            point = (y+z*scale)/rho
            if -12. < point < upper:
                points.append(point)

    def integrand(u):
        return density(u)*ndtr((y-rho*u)/scale)

    value, err = quad(integrand, -12., upper, points=sorted(set(points)),
                      epsabs=2.e-14, epsrel=1.e-13)
    return value, err+2.*ndtr(-12.)


def integrate(low, high, a, b, c, x, order):
    """Integrate explicitly over two independent reading innovations."""
    root = np.linalg.cholesky(b)
    effect = np.linalg.solve(root, c.T).T
    cov = a-effect@effect.T
    np.linalg.cholesky(cov)
    sd = np.sqrt(np.diag(cov))
    t, w = leggauss(order)

    def axis(left, right):
        lo = np.maximum(-9., left)
        hi = np.minimum(9., right)
        width = np.maximum(hi-lo, 0.)
        lo = np.minimum(lo, 9.)
        z = lo+.5*(1.+t)*width
        return z, .5*width*w*density(z)

    z1, w1 = axis(low[0]/root[0, 0], high[0]/root[0, 0])
    d = root[1, 0]*z1[:, None]
    z2, w2 = axis((low[1]-d)/root[1, 1], (high[1]-d)/root[1, 1])
    weights = (w2*w1[:, None]).ravel()
    innovation = np.column_stack((np.repeat(z1, order), z2.ravel()))
    y = (x-innovation@effect.T)/sd
    p = ndtr(y[:, 0]) if len(a) == 1 else bivariate(y[:, 0], y[:, 1], cov[0, 1]/(sd[0]*sd[1]))
    return float(weights@p)


def independent(low, high, a, b, c, x, enclosure):
    previous = integrate(low, high, a, b, c, x, 32)
    first = previous
    for order in (64, 128):
        value = integrate(low, high, a, b, c, x, order)
        error = abs(value-previous)
        if order == 64:
            second = value
        if error <= TOL:
            break
        previous = value
    floor, ceiling = float(np.asarray(enclosure.low).item()), float(np.asarray(enclosure.high).item())
    if error > TOL or not floor-TOL <= value <= ceiling+TOL:
        raise ArithmeticError(f"Independent tensor integral differs: {error=}, {value=} vs [{floor}, {ceiling}]")
    return dict(q32=first, q64=second, order=order, integrated=value, order_error=error,
                truncation=4.*ndtr(-9.), floor=floor, ceiling=ceiling)


def monomials():
    rows = []
    for n in ORDERS:
        d = np.array(list(map(float, defects(n))))
        x, w = nodes(n)
        k = np.arange(1, len(d)+1)
        ref = 1.-k*(x**(k[:, None]-1)@w)
        error = np.max(np.abs(ref-d))
        if error > TOL:
            raise ArithmeticError("Numerical monomial errors differ")
        rows.append(dict(nodes=n, powers=len(d), exact_zero=2*n, first=d[2*n],
                         largest=d.max(), error=error))
    return rows


def owen_checks():
    tests = (
        (0., 0.), (.8, .8), (.5, -.5), (-.5, -.7), (1.e-16, -.5), (-.5, 0.),
        (-1.e-13, 0.), (-.7, 2.), (1.e-30, -1.e-30), (0., 1.e-15),
        (1.1, 1.1+1.e-12), (-1., 1.-1.e-12), (9., 9.), (-10., 7.), (12., -4.),
        (-40., 1.), (np.inf, 1.), (3., -np.inf), (np.inf, np.inf),
    )
    rows = []
    x, y = np.array(tests).T
    for r in (-1., np.nextafter(-1., 0.), -.99999, -.9, -.2, 0., .3, .9, .99999, np.nextafter(1., 0.), 1.):
        direct = bivariate(x, y, r)
        reference = np.array([condition(a, b, r) for a, b in tests])
        errors = abs(direct-reference[:, 0])
        if errors.max()+reference[:, 1].max() > CDF_ERROR:
            raise ArithmeticError("Owen probability differs from conditional integration")
        for (a, b), value, (ref, allowance), err in zip(tests, direct, reference, errors, strict=True):
            rows.append(dict(first=a, second=b, correlation=r, cdf=value, integral=ref,
                             allowance=allowance, error=err))
    return rows


def blocks():
    cases = (
        ("positive", .35, .4, [[.12, .25], [.51, .43]]),
        ("negative", -.35, -.4, [[.12, -.3], [-.51, .32]]),
        ("mixed", .05, .35, [[.25, .55], [.1, -.47]]),
        ("independent", .4, -.32, [[0., 0.], [0., 0.]]),
        ("row", -.6, .4, [[0., -.4], [0., .1]]),
        ("diagonal", 0., 0., [[.85, 0.], [0., -.4]]),
        ("duplicate", 1., -.3, [[.25, -.42], [.25, -.42]]),
    )
    readings = (([-np.inf, -np.inf], [.2, .5]), ([-.4, -np.inf], [.8, -.1]),
                ([-1., -.2], [.4, .5]))
    rows = []
    for name, rx, ry, source in cases:
        c = np.array(source)
        a = np.array([[1., rx], [rx, 1.]])
        b = np.array([[1., ry], [ry, 1.]])
        w = np.linalg.solve(np.linalg.cholesky(b), c.T).T
        shared = w@w.T
        h = shared+np.diag(np.diag(a-shared))
        for test, (low, high) in enumerate(readings):
            lo, hi = np.array(low, float), np.array(high, float)
            x = np.array([.3, -.2])
            for kind, prior, n in (("j", a, 2), ("h", h, 2), ("a", a[:1, :1], 1)):
                cc = c[:n]
                duplicate = name == "duplicate" and kind == "j"
                limits, rule, remainder = evaluate(prior, b, cc, x[:n], lo, hi, .01,
                                                    coincident=duplicate)
                if duplicate:
                    ref = independent(lo, hi, a[:1, :1], b, c[:1], x[1:], limits)
                else:
                    ref = independent(lo, hi, prior, b, cc, x[:n], limits)
                rows.append(dict(case=name, event=test, kind=kind, rho=rule.rho,
                                 nodes=rule.order, remainder=remainder, **ref))
    return rows


def controls():
    return dict(owen=owen_checks(), defects=monomials(), synthetic=blocks())
