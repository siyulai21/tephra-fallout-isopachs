"""Offline bounds on full-circle means from fixed-budget point readings.

All volume, thickness, angular and rate limits use the same units and exact
support as the complete-ring problem. Effective tolerances only encode an
upper certificate. Lower examples require the original physical reports.
"""

from dataclasses import dataclass, replace
from fractions import Fraction as Q
from itertools import product

from .calibration_minimax import (
    PRECISION, Survey, coefficients, enclosing, law, upper,
)
from .calibration_tangent import ONE, PI, ZERO, check, damp, read_number


INDICES = {
    6: (0, 2, 4, 6, 8, 11),
    8: (0, 2, 3, 4, 6, 8, 9, 11),
    12: tuple(range(12)),
}


@dataclass(frozen=True)
class Cones:
    p_low: Q
    p_high: Q
    q_low: Q
    q_high: Q

    def as_dict(self):
        return {k: str(v) for k, v in vars(self).items()}


def cones(count, slope):
    """Outward enclosures for (exp(x)-1)/x and (1-exp(-x))/x."""
    check(type(count) is int and count >= 1 and isinstance(slope, (Q, int))
          and slope >= 0, "Invalid angular geometry")
    if slope == 0:
        return Cones(ONE, ONE, ONE, ONE)
    lo, hi = (c*slope/count for c in PI)
    a, b = damp(hi)[0], damp(lo)[1]
    check(0 < a <= b < 1, "Unresolved angular exponential")
    result = Cones((1/b-1)/hi, (1/a-1)/lo, (1-b)/hi, (1-a)/lo)
    check(0 < result.q_low <= result.q_high < 1 < result.p_low <= result.p_high,
          "Unresolved angular multipliers")
    return result


@dataclass(frozen=True)
class PointDesign:
    survey: Survey
    sites_per_circle: int
    slope: int

    @property
    def limits(self):
        return cones(self.sites_per_circle, self.slope)

    def definition(self):
        return dict(physical=self.survey.definition(), sites_per_circle=self.sites_per_circle,
                    k_per_radian=str(self.slope), limits=self.limits.as_dict())

    def relaxed(self):
        """Rational outward coefficients for the upper estimator only."""
        p = self.limits
        rho = self.survey.rho*p.p_high/p.q_low
        fraction = (rho-1)/(rho+1)
        absolute = self.survey.minimum*self.survey.offset*p.p_high/(rho+1)
        effective = replace(self.survey, relative=fraction, absolute=absolute)
        check(effective.rho == rho and effective.offset == self.survey.offset*p.p_high,
              "Incorrect error transformation")
        return effective


def roster():
    cases = {}
    for n, length, absolute, slope in product(INDICES, (300, 10000), ("0", "0.005"), (0, 1, 3, 6)):
        radii = tuple(4*2**j for j in INDICES[n])
        s = Survey(f"points-{n}", radii, length, Q(1, 20), Q(absolute))
        check(96 % n == 0 and radii[0] == 4 and radii[-1] == 8192, "Different radius or site budget")
        cases[f"n{n}-k{slope}-L{length}-a{absolute}"] = PointDesign(s, 96//n, slope)
    check(len(cases) == 48, "Incomplete point designs")
    return cases


def shared(design, first, second):
    """One common physical reading per ring for both candidate fields."""
    survey = design.survey
    limits = design.limits
    check(len(first) == len(second) == len(survey.radii), "Missing circular means")
    result = []
    for a, b in zip(first, second, strict=True):
        low = max(ZERO, (max(a[1], b[1])/limits.p_low-survey.absolute)/(1+survey.relative))
        high = (min(a[0], b[0])/limits.q_high+survey.absolute)/(1-survey.relative)
        check(low <= high, "Unresolved shared physical reports")
        result.append(str((low+high)/2))
    return result


def heights(design, means, reports):
    """Enclose each endpoint of the allowable site-thickness interval.

    For angular bound zero the two true endpoints can coincide at a real
    mean known numerically only through enclosures. Nonempty intersection
    follows from the physical inequality checks, not overlap of intervals.
    """
    survey = design.survey
    limits = design.limits
    check(len(means) == len(reports) == len(survey.radii), "Wrong reading count")
    result = []
    for (a, b), y in zip(means, reports, strict=True):
        low = max(ZERO, y*(1-survey.relative)-survey.absolute)
        high = y*(1+survey.relative)+survey.absolute
        check(y >= 0 and high > 0 and limits.q_high*low <= a <= b <= limits.p_low*high,
              "Original site error not attained")
        lower = max(low, a/limits.p_high), max(low, b/limits.p_low)
        upper_pair = min(high, a/limits.q_high), min(high, b/limits.q_low)
        check(0 <= lower[0] <= lower[1] <= upper_pair[1] and lower[0] <= upper_pair[0]
              and 0 < upper_pair[0] <= upper_pair[1], "Crossed site limits")
        result.append(dict(lower=list(map(str, lower)), upper=list(map(str, upper_pair))))
    return result


def construct(design, atoms):
    """Convert an LP's laws to reports in the physical point model."""
    survey = design.survey
    inner = law(survey, atoms["smaller"])[1]
    outer = law(survey, atoms["larger"])[1]
    text = shared(design, inner, outer)
    y = tuple(map(read_number, text))
    return dict(smaller=atoms["smaller"], larger=atoms["larger"], reports=text,
                smaller_sites=heights(design, inner, y), larger_sites=heights(design, outer, y))


def support(design, pair):
    first, a = law(design.survey, pair["smaller"])
    second, b = law(design.survey, pair["larger"])
    y = tuple(map(read_number, pair["reports"]))
    check(heights(design, a, y) == pair["smaller_sites"] and
          heights(design, b, y) == pair["larger_sites"], "Changed site limits")
    check(second[0] > first[1], "Indistinguishable example volumes")
    return second[0]/first[1], first, second, y


def rule(design, proposal):
    """Weights on arithmetic point-report averages, one per ring."""
    survey, p = design.survey, design.limits.p_high
    x, z, t = coefficients(design.relaxed(), proposal)
    weights = tuple(p*(1+survey.relative)*(a-b) for a, b in zip(x, z, strict=True))
    intercept = p*survey.absolute*sum(a+survey.rho*b for a, b in zip(x, z, strict=True))
    return weights, intercept, t+survey.offset*p*sum(x+z)


def audit(design, row):
    check(design.definition() == row["design"], "Changed site design")
    result = dict(target=False)
    low = high = None
    if "examples" in row:
        try:
            low, small, large, y = support(design, row["examples"])
        except ArithmeticError as exc:
            result["pair_problem"] = str(exc)
        else:
            result.update(ratio_lower=enclosing(low), factor_lower=enclosing(low, root=True),
                          smaller_km3_upper=enclosing(small[1], upward=True),
                          larger_km3_lower=enclosing(large[0]))
    if "estimator" in row:
        proposal = row["estimator"]
        try:
            high, result["proofs"] = upper(design.relaxed(), proposal)
        except ArithmeticError as exc:
            result["estimator_problem"] = str(exc)
        if high is not None:
            weights, intercept, ratio = rule(design, proposal)
            check(high == ratio, "Estimator and majorants disagree")
            result.update(ratio_upper=enclosing(high, upward=True),
                          factor_upper=enclosing(high, root=True, upward=True))
    if low is not None and high is not None:
        check(low <= high, "Contradiction in point-sampling comparison")
        statistic = sum(v*a for v, a in zip(y, weights, strict=True))+intercept
        check(statistic >= large[1] and statistic <= high*small[0], "Failed physical estimator")
        result.update(target=high <= PRECISION*low, spread_upper=enclosing(high/low, upward=True))
    return result


def nested(first, second):
    """No ordering between different layouts when nonzero angular variation is allowed."""
    s, t = first.survey, second.survey
    comparable = (s.radii == t.radii and first.sites_per_circle == second.sites_per_circle)
    if first.slope == second.slope == 0:
        comparable = set(s.radii) >= set(t.radii)
    return (comparable and first.slope <= second.slope and s.start >= t.start
            and s.absolute <= t.absolute and s.relative <= t.relative and s.minimum >= t.minimum)
