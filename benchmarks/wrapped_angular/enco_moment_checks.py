"""Before-field controls for the volume-specific comparison."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri

from .enco_moment_transfer import compare, log_caps, log_density, tangency
from .enco_overlap import TOL, Weights


def exact(mass):
    log = np.log(np.asarray(mass, dtype=float))
    return Weights.from_logs(log, log)


def check(value, expected):
    error = abs(value-expected)
    if not np.isfinite(error) or error > TOL:
        raise ArithmeticError("Manufactured control differs from exact value")
    return error


def constant_and_mixed():
    """Two-point mixing gives sharpness below the join and a counterexample to naive Jensen."""
    results = []
    for sd in (0., 1.e-12, 1.e-5, .01, .2, 1., 2., 4.):
        join = tangency(sd)
        if sd == 0.:
            y = np.inf
            x = 1.
            slope = 1.
        else:
            def score(y):
                return log_density(y)-log_ndtr(y)-np.log(sd)

            y = brentq(score, -sd, 40., xtol=1.e-14, rtol=1.e-14)
            if not join.left < y < join.right:
                raise ArithmeticError("Independent root lies outside the tangency bracket")
            x = np.exp(sd*(y+.5*sd))
            slope = ndtr(y)/x
        ratios = np.array([0., 1.e-307, .01, .8, 1., 2., x/2., x, 1.5*x])
        with np.errstate(divide="ignore"):
            log_ratio = np.log(ratios)
        markov, improved = [np.exp(v) for v in log_caps(log_ratio, join)]
        constant = (ratios > 1.).astype(float) if sd == 0. else ndtr(log_ratio/sd-.5*sd)
        optimal = np.where(ratios < x, slope*ratios, constant)
        if sd == 0.:
            # At a strict tie only the supremum, not the constant mean, equals one.
            optimal = np.minimum(1., ratios)
        for j, u in enumerate(ratios):
            if not (constant[j] <= optimal[j]+TOL and optimal[j] <= improved[j]+TOL
                    and improved[j] <= markov[j]+TOL):
                raise ArithmeticError("Invalid ordering of lognormal and Markov envelopes")
            error = check(improved[j], optimal[j])
            if sd == .2 and u == x/2. and not optimal[j] > constant[j]+.1:
                raise ArithmeticError("Expected a failure of Jensen below tangency")
            results.append(dict(sigma=sd, index=j, ratio=u, constant=constant[j], join=x,
                                slope=slope, optimal=optimal[j], cap=improved[j], markov=markov[j],
                                error=error))
    return results


def budget_examples():
    """Evaluate endpoint, tie, rare-event, active-cap and binding-budget optima."""
    table = (
        ("tie", [1.], [1.], [0.], [.7], .3),
        ("inactive", [1.], [1.], [.8], [.25], .7),
        ("binding", [1.], [1.], [.8], [.7], .25),
        ("zero_cap", [1.], [1.], [1.], [0.], .6),
        ("one_cap", [1.], [1.], [.2], [1.], 1.),
        ("rare", [1.], [1.], [1.], [1.e-300], 1.e-250),
        ("tiny_shift", [1.], [1.], [1.e-14], [1.], .61),
        ("two", [.4, .6], [.3, .7], [.5, 1.], [.05, .95], .3),
        ("atom", [.75, .25], [.25, .75], [0., 0.], [.4, 1.], .52),
    )
    rows = []
    for name, p, q, d, caps, r in table:
        a, b, d, caps = map(np.asarray, (p, q, d, caps))
        with np.errstate(divide="ignore"):
            cap = np.log(caps)
        out, prices = compare(exact(p), exact(q), d, cap, r, 1.)
        if len(a) == 1:
            u = np.array([min(r, caps[0])])
        elif name == "atom":
            # The first label has three times the source odds.
            u = np.array([caps[0], (r-b[0]*caps[0])/b[1]])
        else:
            # Find the optimal split by matching marginal powers, without
            # using a price or a normal-odds threshold from the main code.
            def derivative(t):
                u = np.array([t, (r-b[0]*t)/b[1]])
                scores = np.log(a/b)-d*ndtri(u)-.5*d*d
                return scores[0]-scores[1]

            x = caps[0] if derivative(caps[0]) >= 0. else brentq(derivative, 1.e-20, caps[0])
            u = np.array([x, (r-b[0]*x)/b[1]])
        expected = a@ndtr(ndtri(u)+d)
        if not (b@u <= r+TOL and np.all(u >= 0.) and np.all(u <= caps+TOL)):
            raise ArithmeticError("Bad independent optimizer")
        if min(x["objective"] for x in prices) < expected-TOL:
            raise ArithmeticError("An individual price produced a smaller value than attainable")
        rows.append(dict(example=name, budget=r, expected=expected,
                         error=check(out["p_upper"], expected), **out))
    return rows


def field():
    """Two disjoint patches with a Gaussian common amplitude and Gaussian contrast."""
    sd, du, dz = .45, -.25, .55
    intercept = np.log([.4, .7])
    effect = np.array([.8, -.2])
    log_mean = logsumexp(intercept+.5*(effect**2+sd**2))
    weights = exact([1.])
    records = []
    for threshold in (.1, 1., 10., 100.):
        def integrate(mu, mz):
            def integrand(y):
                base = np.logaddexp(*(intercept+effect*(mu+y)))
                return np.exp(log_density(y))*ndtr((base-np.log(threshold))/sd+mz)

            value, err = quad(integrand, -12., 12., epsabs=2.e-13, epsrel=2.e-13)
            if err+2.*ndtr(-12.) > TOL:
                raise ArithmeticError("Two-patch integral failed")
            return value

        q, p = integrate(0., 0.), integrate(du, dz)
        # Independently condition on the intercept and integrate over the
        # contrast C. With exp(.8 C) and exp(-.2 C), thickness is strictly
        # convex in C, so the sublevel set is an interval or empty.
        def other(mu, mz):
            low_point = np.log(.2*.7/(.8*.4))

            def value(x):
                return np.logaddexp(*(intercept+effect*x))

            cut = (np.log(threshold)-value(low_point))/sd-mz

            def integrand(z):
                level = np.log(threshold)-sd*(mz+z)
                if level <= value(low_point):
                    return 0.
                lo = brentq(lambda x: value(x)-level, -100., low_point)
                hi = brentq(lambda x: value(x)-level, low_point, 100.)
                return np.exp(log_density(z))*(ndtr(hi-mu)-ndtr(lo-mu))

            prob, err = quad(integrand, -12., max(-12., min(cut, 12.)),
                             epsabs=2.e-12, epsrel=2.e-12)
            if err+2.*ndtr(-12.) > TOL:
                raise ArithmeticError("Two-patch control integral failed")
            return 1.-prob

        error = max(check(q, other(0., 0.)), check(p, other(du, dz)))
        log_m, log_g = log_caps(np.array([log_mean-np.log(threshold)]), tangency(sd))
        out, _ = compare(weights, weights, np.array([np.hypot(du, dz)]), log_g, q, np.exp(log_m[0]))
        if not (q <= out["q_direct"]+TOL and p <= out["p_upper"]+TOL):
            raise ArithmeticError("Two-patch event above upper bound")
        records.append(dict(threshold=threshold, sigma=sd, mean=np.exp(log_mean), q=q, p=p,
                            gaussian=np.exp(log_g[0]), markov=np.exp(log_m[0]), error=error, **out))
    return records


def controls():
    return dict(joins=constant_and_mixed(), budgets=budget_examples(), fields=field())
