"""Arithmetic-average tail bounds under a co-located shared Gaussian field."""

from dataclasses import dataclass
from math import erfc, exp, fsum, isfinite, log, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri

from .calibration_receipts import require

TOL = 1.e-9
STEPS = (2048, 8192, 32768)
READINGS = (1.35, 1.4, 1.45)
CUTS = (.025, .975)


def probability(x):
    require(isfinite(x) and -TOL <= x <= 1.+TOL, "Invalid probability")
    return float(x)


def tick(t):
    require(isfinite(t) and t > 0., "Nonpositive or nonfinite threshold")
    return log(t)


def widened(lower, upper):
    require(probability(lower) <= probability(upper), "Reversed bounds")
    return max(0., lower-TOL), min(1., upper+TOL)


def fixed(x):
    lo, hi = widened(x, x)
    if hi < CUTS[0]:
        return "high"
    if lo > CUTS[1]:
        return "low"
    return "covered" if lo > CUTS[0] and hi < CUTS[1] else "unresolved"


def split(bounds, cut):
    """Where can Pr(A>t) and Pr(A>=t) fall relative to a common tail cutoff?"""
    a, b = widened(bounds["minus_left"], bounds["minus_right"])
    c, d = widened(bounds["plus_left"], bounds["plus_right"])
    require(a <= d, "Empty class envelope")
    if d < cut:
        return "all-below"
    if a > cut:
        return "all-above"
    if b < cut < c:
        return "both"
    return "unresolved"


def decision(bounds):
    lower, upper = (split(bounds, cut) for cut in CUTS)
    if lower == "all-below":
        return "high"
    if upper == "all-above":
        return "low"
    if (lower, upper) == ("all-above", "all-below"):
        return "covered"
    return "depends" if "both" in (lower, upper) else "unresolved"


def refine(bounds):
    """Refine an ambiguous cutoff only if a numerical bracket overlaps it."""
    for cut in CUTS:
        if split(bounds, cut) == "unresolved":
            for sign in ("minus", "plus"):
                a, b = widened(bounds[sign+"_left"], bounds[sign+"_right"])
                if a <= cut <= b:
                    return True
    return False


def log_tail_means(nu, u):
    """Values of log E[exp(nu*Z) | Z below / above the quantile of u]."""
    require(isfinite(nu) and nu > 0., "Invalid residual deviation")
    q = np.asarray(u, float)
    require(q.ndim == 1 and np.isfinite(q).all() and np.all((0. < q) & (q < 1.)),
            "Use interior probabilities only")
    z = ndtri(q)
    mu = .5*nu*nu
    a = mu + log_ndtr(z-nu) - log_ndtr(z)
    b = mu + log_ndtr(nu-z) - log_ndtr(-z)
    require(np.isfinite(a).all() and np.isfinite(b).all() and np.all(a <= mu+TOL)
            and np.all(b >= mu-TOL), "Invalid conditional tail mean")
    return a, b


def adaptive(m, s, nu, t, *, upper):
    """Separate scalar quadrature on normal scale; two omitted tails below 1.6e-23."""
    x = tick(t)
    require(isfinite(s) and isfinite(nu) and isfinite(m) and min(s, nu) > 0., "Bad component")

    def normal(z):
        return .5*erfc(-z/sqrt(2.))

    def integrand(z):
        ratio = (normal(nu-z)/normal(-z) if upper else normal(z-nu)/normal(z))
        h = .5*nu**2+log(ratio)
        return normal((m+h-x)/s)*exp(-z*z/2.)/sqrt(2.*pi)

    val, err = quad(integrand, -10., 10., points=np.arange(-9, 10),
                    epsabs=2.e-12, epsrel=2.e-12, limit=200)
    require(isfinite(err) and 0. <= err < TOL, "Adaptive integration not resolved")
    return probability(val), err


@dataclass
class Law:
    weight: np.ndarray
    mean: np.ndarray
    common_variance: np.ndarray
    independent_variance: np.ndarray

    def __post_init__(self):
        self.weight, self.mean, self.common_variance, self.independent_variance = a = [
            np.asarray(x, dtype=float) for x in
            (self.weight, self.mean, self.common_variance, self.independent_variance)]
        require(self.weight.ndim == 1 and self.weight.size > 0 and
                all(x.shape == self.weight.shape and np.isfinite(x).all() for x in a),
                "Invalid marginal arrays")
        require(all((x > 0.).all() for x in (self.weight, *a[2:])), "Nonpositive weight or variance")
        self.weight_sum = fsum(self.weight)
        require(abs(self.weight_sum-1.) <= 1.e-10, "Wrong weight sum")
        self.weight = self.weight / self.weight_sum
        self.sd = np.sqrt(self.common_variance)
        self.nu = np.sqrt(self.independent_variance)

    def average(self, v):
        return probability(fsum(self.weight*v))

    def benchmarks(self, t):
        x = tick(t)
        v = self.common_variance + self.independent_variance
        diff = self.mean - x
        z = (diff + .5*self.independent_variance)/self.sd
        ld = diff + .5*v
        one = self.average(ndtr(diff/np.sqrt(v)))
        many = self.average(ndtr(z))
        glob = probability(exp(min(float(logsumexp(ld, b=self.weight)), 0.)))
        label = self.average(np.exp(np.minimum(0., ld)))
        conditional = self.average(ndtr(z) + np.exp(ld + log_ndtr(-z-self.sd)))
        require(max(one, many) <= conditional+TOL and conditional <= label+TOL and label <= glob+TOL,
                "Markov conditioning increased a bound")
        return dict(single=one, iid_limit=many, markov_global=glob,
                    markov_label=label, markov_shared=conditional)

    def sums(self, t, n):
        """Left and right sums, separately for every component, in bounded memory."""
        x = tick(t)
        require(type(n) is int and n >= 2, "Invalid uniform cell count")
        u = np.arange(1, n)/n
        # At z=-infinity the two integrands are 0 and p. At +infinity they are p and 1.
        p = ndtr((self.mean+.5*self.independent_variance-x)/self.sd)
        total = np.empty((2, p.size))
        for nu in np.unique(self.nu):
            indices = np.flatnonzero(self.nu == nu)
            for sign, h in enumerate(log_tail_means(nu, u)):
                require(np.all(np.diff(h) >= -TOL), "Nonmonotone conditional mean")
                for start in range(0, len(indices), 64):
                    ix = indices[start:start+64]
                    a = (self.mean[ix, None]-x)+h
                    a /= self.sd[ix, None]
                    ndtr(a, out=a)
                    total[sign, ix] = a.sum(axis=1)
        a, b = total
        terms = dict(minus_left=a/n, minus_right=(a+p)/n, plus_left=(b+p)/n, plus_right=(b+1.)/n)
        require(max(np.max(np.abs(terms["minus_right"]-terms["minus_left"]-p/n)),
                    np.max(np.abs(terms["plus_right"]-terms["plus_left"]-(1.-p)/n))) <= TOL,
                "Incorrect telescope widths")
        require(np.all(terms["minus_right"] <= p+TOL) and np.all(p <= terms["plus_left"]+TOL),
                "Conditional means violated their natural order")
        return terms

    def brackets(self, t, n, benchmarks):
        cells = self.sums(t, n)
        bounds = {k: self.average(v) for k, v in cells.items()}
        p, q = benchmarks["single"], benchmarks["iid_limit"]
        require(bounds["minus_left"] <= min(p, q)+TOL and max(p, q) <= bounds["plus_right"]+TOL,
                "Benchmark outside class envelope")
        require(bounds["plus_left"] <= benchmarks["markov_shared"]+TOL,
                "Jensen upper inconsistent with Markov")
        require(abs(bounds["minus_right"]-bounds["minus_left"]-q/n) <= TOL
                and abs(bounds["plus_right"]-bounds["plus_left"]-(1.-q)/n) <= TOL,
                "Incorrect total sum widths")
        return cells, bounds

    def controls(self, t, cells, indices):
        result = []
        for i in indices:
            for key in ("minus", "plus"):
                value, error = adaptive(self.mean[i], self.sd[i], self.nu[i], t, upper=key == "plus")
                low, high = (cells[key+"_"+name][i] for name in ("left", "right"))
                require(low-TOL <= value <= high+TOL, "Adaptive value outside monotone sums")
                result.append(dict(thickness_cm=t, packet_index=i, sign=key, left=low, right=high,
                                   normal_integral=value, quad_error=error))
        return result


def check_nested(coarse, fine):
    for sign in ("minus", "plus"):
        require(np.all(fine[sign+"_left"] >= coarse[sign+"_left"]-TOL)
                and np.all(fine[sign+"_right"] <= coarse[sign+"_right"]+TOL),
                "Sums not nested")


def tightening(base, bounds):
    """Descriptive comparisons protected by outward allowances on both operands."""
    lo, hi = widened(bounds["plus_left"], bounds["plus_right"])
    out = {}
    for key in ("markov_global", "markov_label", "markov_shared"):
        a, b = widened(base[key], base[key])
        out[key+"_decrease_low"] = max(0., a-hi)
        out[key+"_decrease_high"] = max(0., b-lo)
    a, b = widened(base["markov_global"], base["markov_global"])
    out["at_least_twofold"] = "yes" if 2.*hi <= a else "no" if 2.*lo > b else "unresolved"
    out["shared_alone_high"] = widened(base["markov_shared"], base["markov_shared"])[1] < CUTS[0]
    return out


def evaluate(law, t, indices):
    base = law.benchmarks(t)
    prev = bounds = None
    runs = []
    for n in STEPS:
        cells, bounds = law.brackets(t, n, base)
        if prev is not None:
            check_nested(prev, cells)
        runs.append(dict(thickness_cm=t, cells=n, **bounds))
        if n == STEPS[1] and not refine(bounds):
            break
        prev = cells
    lo, hi = widened(bounds["minus_left"], bounds["plus_right"])
    row = dict(**runs[-1], **base, minimum_survival=lo, maximum_survival=hi,
               single_status=fixed(base["single"]), iid_limit_status=fixed(base["iid_limit"]),
               lower_cut=split(bounds, CUTS[0]), upper_cut=split(bounds, CUTS[1]),
               all_averages=decision(bounds), **tightening(base, bounds))
    return row, runs, law.controls(t, cells, indices)
