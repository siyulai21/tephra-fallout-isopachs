"""Independent contour-law calculations for the Taal publication check.

x is square root of enclosed area in km. T is in cm. These historical
integration conventions are separate from the repository's mapped core.
"""
from dataclasses import dataclass
from math import exp, expm1, inf, log

import numpy as np
from scipy.integrate import quad
from scipy.ndimage import minimum_filter
from scipy.optimize import brentq, minimize

FACTOR = 1.e-5


def line(x, y):
    """Intercept and positive decay rate."""
    u = x - x.mean()
    rate = -(u @ (y-y.mean()))/(u @ u)
    return y.mean()+rate*x.mean(), rate


def exponential_segment(start, stop, log_t0, rate):
    """Integral in km³, including the flat limit."""
    if rate == 0:
        return FACTOR*exp(log_t0)*(stop**2-start**2)

    def remaining(x):
        return 0. if x == inf else exp(log_t0-rate*x)*(1.+rate*x)

    return 2.*FACTOR*(remaining(start)-remaining(stop))/rate**2


@dataclass(frozen=True)
class Profile:
    family: str
    params: tuple
    start: float = 0.
    stop: float = inf

    def depth(self, x):
        """Unclipped thickness for x > 0. Power-law integration bounds apply separately."""
        if self.family == "exponential":
            a, k, b, h, cross = self.params
            return exp(a-k*x if x <= cross else b-h*x)
        if self.family == "power":
            a, m = self.params
            return exp(a-m*log(x))
        theta, scale, n = self.params
        u = x/scale
        return theta*u**(n-2.)*exp(-u**n)

    def volume(self, left=0., right=inf):
        """Integrate only on the support of each method."""
        lo, hi = max(left, self.start), min(right, self.stop)
        if hi <= lo:
            return 0.
        if self.family == "exponential":
            a, k, b, h, cross = self.params
            mid = max(lo, min(hi, cross))
            return exponential_segment(lo, mid, a, k)+exponential_segment(mid, hi, b, h)
        if self.family == "power":
            a, m = self.params
            q = 2.-m
            ratio = log(hi/lo)
            span = expm1(q*ratio)/q if q else ratio
            return 2.*FACTOR*exp(a)*lo**q*span
        theta, scale, n = self.params
        return 2.*FACTOR*theta*scale**2/n*(exp(-(lo/scale)**n)-exp(-(hi/scale)**n))

    def crossing(self, cap):
        if cap <= 0:
            raise ValueError("Cap must be positive")
        if self.family == "weibull" and self.params[-1] > 2:
            raise ValueError("Nonmonotone Weibull")
        # All fitted crossings lie in this range. Avoid evaluating T(0).
        lo = max(1.e-12, self.start)
        hi = min(1.e6, self.stop)
        if self.depth(lo) <= cap:
            return self.start
        if self.depth(hi) >= cap:
            if self.stop == inf:
                raise ArithmeticError("No finite crossing found")
            return self.stop
        return brentq(lambda x: self.depth(x)-cap, lo, hi)

    def capped(self, cap):
        x = self.crossing(cap)
        return FACTOR*(x*x-self.start**2)*cap+self.volume(x)

    def integrate(self, left=0., right=inf, cap=inf):
        """Quadrature check independent of the analytic primitives."""
        lo, hi = max(left, self.start), min(right, self.stop)
        if hi <= lo:
            return 0.
        cuts = [lo, hi]
        if self.family == "exponential":
            cuts.append(self.params[-1])
        if cap < inf:
            cuts.append(self.crossing(cap))
        if self.family == "weibull":
            cuts.append(self.params[1])
        cuts = sorted({x for x in cuts if lo <= x <= hi})

        def f(x):
            return 2.*FACTOR*x*min(self.depth(x), cap)

        total = 0.
        for a, b in zip(cuts, cuts[1:]):
            if a == 0. and self.family == "weibull":
                # Regularize x^(n-1) near zero even at the lower shape bound.
                total += quad(lambda u: f(b*u**10)*10.*b*u**9, 0., 1., epsabs=1.e-11)[0]
            else:
                total += quad(f, a, b, epsabs=1.e-11)[0]
        return total


def log_fits(x, t, shared=3, cutoff=130.):
    """The indexed breaking point belongs to both regressions."""
    if not 0 < shared < len(x)-1 or cutoff < x[-1]:
        raise ValueError("Check break or distal cutoff")
    y = np.log(t)
    a, k = line(x[:shared+1], y[:shared+1])
    b, h = line(x[shared:], y[shared:])
    if not k > h > 0:
        raise ValueError("Expected two distinct thinning rates")
    cross = (a-b)/(k-h)
    if cross <= 0.:
        raise ValueError("Invalid join")
    c, m = line(np.log(x), y)
    proximal = exp((c-a)/m)
    if not 0. < proximal < cutoff:
        raise ValueError("Empty power-law domain")
    return (Profile("exponential", (a, k, b, h, cross)),
            Profile("power", (c, m), proximal, cutoff))


def relative(params, x, t):
    """Profile theta out of the relative SSE. Derivatives in log scale and log shape."""
    scale, n = np.exp(params)
    u = np.log(x/scale)
    s = np.exp(n*u)
    base = (n-2.)*u-s-np.log(t)
    peak = base.max()
    w = np.exp(base-peak)
    amp = w.sum()/(w @ w)
    ratio = amp*w
    residual = ratio-1.
    grad = np.array([2.-n+n*s, n*u*(1.-s)]) @ (2.*ratio*residual)
    return residual @ residual, grad, log(amp)-peak


def weibull(x, t, lower=5., resolution=32):
    """Scan the box including its edges, then refine distinct grid basins."""
    bounds = np.log([[lower, 20.], [.2, 20.]])
    l, n = (np.linspace(a, b, resolution+1) for a, b in bounds)
    grid = np.stack(np.meshgrid(l, n), axis=-1).reshape(-1, 2)
    scale, shape = np.exp(grid.T)[:, :, None]
    u = np.log(x/scale)
    base = (shape-2.)*u-np.exp(shape*u)-np.log(t)
    w = np.exp(base-base.max(axis=1)[:, None])
    loss = (len(x)-w.sum(axis=1)**2/(w*w).sum(axis=1)).reshape(len(n), len(l))
    # A flat high-loss plateau can occur when the distal ratios all underflow.
    local = (minimum_filter(loss, size=3) == loss) & (loss < len(x)-1.-1.e-8)
    guesses = grid[local.ravel()]
    if not len(guesses):
        raise ArithmeticError("No resolvable Weibull basin")
    trials = [minimize(lambda p: relative(p, x, t)[:2], seed, jac=True, bounds=bounds,
                       method="L-BFGS-B", options=dict(gtol=1.e-11, ftol=1.e-15, maxls=50))
              for seed in guesses]
    best = min(trials, key=lambda fit: fit.fun)
    if not best.success:
        raise ArithmeticError(best.message)
    _, _, logtheta = relative(best.x, x, t)
    scale, n = np.exp(best.x)
    return Profile("weibull", (exp(logtheta), scale, n))


def interpolate(x, t):
    """Integrate straight lines in log thickness between observed area ranks."""
    total = 0.
    for i in range(1, len(t)):
        a, k = line(x[i-1:i+1], np.log(t[i-1:i+1]))
        total += exponential_segment(x[i-1], x[i], a, k)
    return total


def envelope(areas, t, cap=100., cutoff=130.):
    if not (np.all(np.diff(areas) > 0) and np.all(np.diff(t) < 0)
            and 0. < areas[0] and 0. < t[-1] and t[0] <= cap and areas[-1] < cutoff**2):
        raise ValueError("Inconsistent area or thickness order, cap or support")
    width = np.diff(np.r_[0., areas, cutoff**2])
    return FACTOR*(width[:-1] @ t), FACTOR*(width @ np.r_[cap, t])


def witness(areas, t, power, cap=100., cutoff=130.):
    """Continuous, nonincreasing interpolation in area with prescribed endpoint depths."""
    if power <= 0.:
        raise ValueError("Positive exponent required")
    knots = np.r_[0., areas, cutoff**2]
    depths = np.r_[cap, t, 0.]

    def profile(a):
        i = np.searchsorted(knots, a, side="right")-1
        if a >= knots[-1]:
            return 0.
        if a < 0.:
            raise ValueError("Negative area")
        u = (a-knots[i])/(knots[i+1]-knots[i])
        return depths[i]-(depths[i]-depths[i+1])*u**power

    return profile
