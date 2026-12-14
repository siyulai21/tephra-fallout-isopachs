"""Affine equality, truncated Gaussian and independent tail controls."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtr, ndtri

from .enco_convex_volume import GUARD, PDF, bound, mills, plane, support
from .enco_overlap import LOG_TOL, TOL


def check(value, reference, tol=TOL):
    error = float(abs(value-reference))
    if not np.isfinite(error) or error > tol:
        raise ArithmeticError(f"Control error {error} above {tol}")
    return error


def density(x):
    return np.exp(-.5*x*x-PDF)


def quadrature(f, lo, hi, points=()):
    split = sorted(set(t for t in points if lo < t < hi))
    value, error = quad(f, lo, hi, points=split or None, epsabs=1.e-13, epsrel=1.e-12)
    if error > TOL or not np.isfinite(value):
        raise ArithmeticError("Independent Gaussian integration failed")
    return value


def tail_checks():
    """Check the Mills ratio and log CDF by scaled tail integration."""
    rows = []
    for end in (-104., -90., -64., -50., -40., -20., -10., -1., -.01, 0., 1., 4., 8.):
        if end <= 0.:
            # Φ(y)/φ(y) = ∫_0^∞ exp(yt−t²/2) dt. Rescale the narrow tail.
            rate = max(1., -end)
            integral = quadrature(lambda u: np.exp(end*u/rate-.5*(u/rate)**2), 0., np.inf)/rate
            expected = 1./integral
            log_expected = -.5*end*end-PDF+np.log(integral)
        else:
            probability = quadrature(density, -np.inf, end)
            log_expected = np.log(probability)
            expected = density(end)/probability
        t = max(1., -40.-end) if end <= 7. else .3
        a = min(8., end+t)
        t = a-end
        if t > .1:
            tangent = plane(t, a, .1, .23, .75, -.2)
            value = .5*t*t+log_expected-.023-.75*np.sqrt(t*t-.01)
            slope = t-expected-.75*t/np.sqrt(t*t-.01)
            value_error = check(tangent.value, value, LOG_TOL)
            slope_error = check(tangent.slope, slope)
        else:
            value_error = slope_error = None
        rows.append(dict(end=end, log_cdf=log_ndtr(end), ratio=float(mills(end)),
                         log_error=check(log_ndtr(end), log_expected, LOG_TOL),
                         ratio_error=check(mills(end), expected),
                         value_error=value_error, slope_error=slope_error))
    return rows


def affine():
    """A supporting plane can be sharp for an abstract Gaussian affine log volume."""
    rows = []
    for s in (.05, .4, 1., 3.):
        for c, b in ((0., 0.), (.3, 0.), (.2, .4), (2., 3.)):
            for slope in (s, s+.4, s+2., s+6.):
                if slope == s and b:
                    continue
                # At the chosen point N=0, or the independent-intercept
                # boundary is the minimizer. Take log T=0 and choose the
                # field intercept so the target probability is known.
                extra = np.sqrt((slope-s)*(slope+s))
                z = slope-b*slope/extra if extra else s-1.
                offset = -s*c-extra*b-slope*z
                x = offset+.5*slope*slope
                lower, _ = support(x, s, np.inf, c, b)
                log_p, _ = bound(x, s, 0., 0., c, b, 0., points=True)
                expected = ndtr(-z)
                rows.append(dict(sigma=s, projection=c, other=b, slope=slope, log_moment=x,
                                 z=z, lower=float(lower), expected=expected, ceiling=float(np.exp(log_p)),
                                 probit_error=check(lower, z, LOG_TOL),
                                 before_error=check(ndtr(-lower), expected),
                                 guarded_error=check(np.exp(log_p), ndtr(GUARD-z))))
    return rows


def patches():
    """Compare two integration orders for a volume with opposing Gaussian responses."""
    base = np.log([.4, .7])
    load = np.array([.8, -.2])
    s = .45
    turn = np.log(.2*.7/(.8*.4))

    def profile(x):
        return np.logaddexp(*(base+load*x))

    rows = []
    for lo, hi in ((-np.inf, np.inf), (-np.inf, .8), (-.3, 1.)):
        unrestricted = np.isneginf(lo) and np.isposinf(hi)
        alpha_q = ndtr(hi)-ndtr(lo)
        moment = np.exp(base+.5*(load**2+s*s))@(ndtr(hi-load)-ndtr(lo-load))
        direct = quadrature(lambda x: density(x)*np.exp(profile(x)+.5*s*s), max(lo, -12.), min(hi, 12.))
        mean_error = check(np.log(moment), np.log(direct), LOG_TOL)
        for c, b in ((0., 0.), (.3, .5), (.15, 1.5)):
            target = ndtr(hi-b)-ndtr(lo-b)
            reproduced = quadrature(lambda x: density(x)*np.exp(b*x-.5*b*b),
                                      max(lo, -12.), min(hi, 14.))
            event_error = check(np.log(target), np.log(reproduced), LOG_TOL)
            for threshold in (.4, 1., 3., 12.):
                level = np.log(threshold)

                def conditional(x):
                    return density(x-b)*ndtr((profile(x)-level)/s+c)

                value = quadrature(conditional, max(lo, -12.), min(hi, 14.))/target
                # Reverse the conditioning. For a fixed intercept the
                # non-exceedance set is a convex interval or empty.
                def other(z):
                    cap = level-s*(z+c)
                    if cap <= profile(turn):
                        return 0.
                    left = brentq(lambda x: profile(x)-cap, -100., turn)
                    right = brentq(lambda x: profile(x)-cap, turn, 100.)
                    mass = ndtr(min(hi, right)-b)-ndtr(max(lo, left)-b)
                    return density(z)*max(0., mass)

                cuts = [(level-profile(x))/s-c for x in (turn, lo, hi) if np.isfinite(x)]
                reverse = 1.-quadrature(other, -12., 12., cuts)/target
                error = check(value, reverse)
                cap, audit = bound(np.log(moment/threshold), s, np.log(alpha_q), np.log(target),
                                   c, b, 0., points=unrestricted)
                if value > np.exp(cap)+TOL or audit["evaluated"] != 1:
                    raise ArithmeticError("Comparison failed to cover two-patch conditional probability")
                rows.append(dict(low=lo, high=hi, projection=c, other=b, threshold=threshold,
                                 alpha_source=alpha_q, alpha_target=target, event_error=event_error,
                                 moment=moment, mean_error=mean_error, probability=value,
                                 reversed=reverse, check_error=error, upper=float(np.exp(cap))))
    return rows


def normalization():
    # A={X≤0}, f=(X+W)/sqrt(2). The normalized CDF has a nonconcave probit.
    rows = []
    for t in (-1., 0., 1.):
        cdf = 1.-ndtr(-t)**2
        value = quadrature(lambda x: density(x)*ndtr(np.sqrt(2.)*t-x), -np.inf, 0.)
        rows.append(dict(level=t, probability=cdf, integral=2.*value, error=check(cdf, 2.*value),
                         probit=ndtri(cdf), joint_probit=ndtri(.5*cdf)))
    for key, sign in (("probit", -1.), ("joint_probit", 1.)):
        gap = rows[1][key]-.5*(rows[0][key]+rows[2][key])
        if sign*gap <= TOL:
            raise ArithmeticError("Missing normalization counterexample")
    return rows


def controls():
    return dict(mills=tail_checks(), affine=affine(), patches=patches(), normalization=normalization())
