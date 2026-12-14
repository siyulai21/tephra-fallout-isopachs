"""Solver-free paired fields and linear estimates under bounded log slopes.

SLOPES.md gives the physical class and the dual argument. Every switch is
a rational distance. Ring heights and both volume integrals are bounded
outwards using only integers and rational arithmetic.
"""

from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache

from .calibration_minimax import PRECISION, enclosing
from .calibration_tangent import C, DISK, ONE, ZERO, check, damp, floor, read_number


BITS = 240


@dataclass(frozen=True)
class Problem:
    radii: tuple
    slow: Q
    fast: Q
    relative: Q = Q(1, 20)
    minimum: Q = Q(25)

    def __post_init__(self):
        check(self.radii and tuple(sorted(set(self.radii))) == self.radii
              and all(isinstance(r, (int, Q)) for r in self.radii)
              and 0 < self.radii[0] and self.radii[-1] < DISK, "Bad radii")
        check(all(isinstance(z, Q) for z in (self.slow, self.fast, self.relative, self.minimum))
              and 0 <= self.slow <= self.fast and 0 < self.relative < 1 and self.minimum > 0,
              "Bad slope or tolerance")

    @property
    def rho(self):
        return (1+self.relative)/(1-self.relative)

    @property
    def gaps(self):
        return tuple(b-a for a, b in zip(self.radii, self.radii[1:]))

    @classmethod
    def from_survey(cls, survey):
        check(survey.absolute == 0, "Only relative errors in the numerical comparison")
        return cls(survey.radii, survey.start, survey.end, survey.relative, survey.minimum)


def outward(value, *, up):
    """Dyadic truncation at relative precision, including negative endpoints."""
    if not value:
        return ZERO
    shift = value.numerator.bit_length()-value.denominator.bit_length()-BITS
    unit = Q(1 << shift) if shift >= 0 else Q(1, 1 << -shift)
    edge = (-floor(-value/unit) if up else floor(value/unit))*unit
    check(edge >= value if up else edge <= value, "Wrong dyadic direction")
    return edge


def bounds(low, high):
    check(low <= high, "Reversed interval")
    return outward(low, up=False), outward(high, up=True)


@lru_cache(maxsize=8192)
def exponential(t):
    """Enclose exp(t) without a floating-point exponent range limit."""
    check(isinstance(t, Q), "Use rational exponents")
    if not t:
        return ONE, ONE
    depth = max(0, t.numerator.bit_length()-t.denominator.bit_length()+1)
    magnitude = abs(t)/(1 << depth)
    check(magnitude <= 1, "Insufficient exponent reduction")
    a, b = damp(magnitude)
    check(0 < a <= b <= 1, "Unusable elementary bounds")
    if t > 0:
        a, b = 1/b, 1/a
    for _ in range(depth):
        a, b = bounds(a*a, b*b)
    return a, b


def integral(rate, centre, start, end):
    """Bulk volume from the extension with unit height at centre."""
    check(0 <= start <= end <= DISK and 0 <= centre <= DISK and rate >= 0, "Bad integral")
    if start == end:
        return ZERO, ZERO
    if not rate:
        lo = hi = Q(end*end-start*start)/2
    else:
        a, b = exponential(rate*(centre-start))
        c, d = exponential(rate*(centre-end))
        lo = ((1+rate*start)*a-(1+rate*end)*d)/rate**2
        hi = ((1+rate*start)*b-(1+rate*end)*c)/rate**2
    return bounds(C[0]*max(ZERO, lo), C[1]*hi)


def partitions(problem, switches):
    """Upper and lower extension weights and symbolic log heights starting at zero."""
    u = tuple(map(read_number, switches))
    check(len(u) == len(problem.gaps) and all(0 <= x <= h for x, h in zip(u, problem.gaps)),
          "Invalid switch partition")
    a, b, sites = problem.slow, problem.fast, problem.radii
    logs = [ZERO]
    for x, h in zip(u, problem.gaps, strict=True):
        logs.append(logs[-1]-a*x-b*(h-x))

    def assigned(upper):
        pairs = []
        # On either side of its assigned circle the selected extension has a different rate.
        left, right = (b, a) if upper else (a, b)
        edges = [ZERO, *(sites[i]+x if upper else sites[i+1]-x for i, x in enumerate(u)), DISK]
        for i, r in enumerate(sites):
            lo, hi = integral(left, r, edges[i], r)
            p, q = integral(right, r, r, edges[i+1])
            pairs.append(bounds(lo+p, hi+q))
        return pairs

    return assigned(True), assigned(False), logs


def weighted_sum(terms, heights):
    pairs = list(zip(terms, heights, strict=True))
    low = sum(j[0]*v[0] for j, v in pairs)
    high = sum(j[1]*v[1] for j, v in pairs)
    check(0 < low <= high, "Unverified positive volume")
    return bounds(low, high)


def cone_limit(problem, c, d, ratio):
    """Upper bound the signed residual over feasible vectors with first entry one."""
    check(len(c) == len(d) == len(problem.radii) and min((*c, *d, ratio)) >= 0,
          "Bad estimator weights")
    signed = [problem.rho*x-ratio*y for x, y in zip(c, d, strict=True)]
    high = signed[-1]
    for w, h in reversed(list(zip(signed[:-1], problem.gaps, strict=True))):
        ends = (*exponential(-problem.slow*h), *exponential(-problem.fast*h))
        high = outward(w+max(z*high for z in ends), up=True)
    return high


def verify(problem, switches):
    """Verify a pair and seek a certified rule using the same partitions."""
    c, d, logs = partitions(problem, switches)
    heights = list(map(exponential, logs))
    m, n = weighted_sum(d, heights)
    p, q = weighted_sum(c, heights)
    low, high = bounds(problem.rho*p/n, problem.rho*q/m)
    check(low > 1, "Failed strict ordering of the fields")
    v = problem.minimum
    weights = []
    for r, exp, (a, b), (_, upper), (lower, _) in zip(
            problem.radii, logs, heights, c, d, strict=True):
        x, y = bounds(v*a/((1-problem.relative)*n), v*b/((1-problem.relative)*m))
        check(0 < x <= y, "Unverified positive report")
        weights.append(dict(radius_km=str(r), exponent=str(exp), report_low=str(x), report_high=str(y),
                            c_upper=str(upper), d_lower=str(lower),
                            multiplier=str((1+problem.relative)*upper)))
    result = dict(ratio_lower=enclosing(low), pair_ratio_upper=enclosing(high, upward=True),
                  factor_lower=enclosing(low, root=True), larger_volume_lower=enclosing(v*low),
                  larger_volume_upper=enclosing(v*high, upward=True), target=False)
    trials = []
    for k in range(10, 3, -1):
        ratio = high*(1+Q(1, 10**k))
        residual = cone_limit(problem, [x[1] for x in c], [y[0] for y in d], ratio)
        trials.append(dict(k=k, ratio=str(ratio), residual_upper=str(residual), verified=residual <= 0))
        if residual <= 0:
            factor = enclosing(ratio, upward=True, root=True)
            check(read_number(factor)**2 >= ratio >= low, "Invalid reported factor")
            result.update(ratio_upper=enclosing(ratio, upward=True), factor_upper=factor,
                          target=ratio <= PRECISION*low, spread_upper=enclosing(ratio/low, upward=True))
            break
    return dict(summary=result, weights=weights, trials=trials)
