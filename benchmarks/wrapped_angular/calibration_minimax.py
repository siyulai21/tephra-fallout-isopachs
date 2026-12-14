"""Solver-free verification of volume factor bounds for full-circle reports.

MINIMAX.md fixes the physical class and error convention. Witnesses are exact
strings. The verified estimator applies to every admissible report. Its two
support inequalities use positive scaling to keep the F coefficient at ±1.
"""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product
from math import isqrt

from .calibration_tangent import DISK, ZERO, Slack, check, damp, floor, prove, read_number, volume


INNER = (4, 8, 16, 32, 64, 128)
LAYOUTS = {
    "inner": INNER,
    "nearby": INNER + (256, 512),
    "distant": INNER + (1024, 8192),
    "wide": tuple(2*3**j for j in range(8)),
    "twelve": tuple(4*2**j for j in range(12)),
}
SCALES = (300, 3000, 10000, 0)
RELATIVE = ("0.005", "0.05")
ABSOLUTE = ("0", "0.005")
PRECISION = Q(10001, 10000)


@dataclass(frozen=True)
class Survey:
    layout: str
    radii: tuple
    longest: int
    relative: Q
    absolute: Q
    minimum: Q = Q(25)

    def __post_init__(self):
        check(self.radii and tuple(sorted(set(self.radii))) == self.radii and
              0 < self.radii[0] and self.radii[-1] <= DISK, "Invalid ring layout")
        check(all(isinstance(r, (int, Q)) for r in self.radii) and
              all(isinstance(v, Q) for v in (self.relative, self.absolute, self.minimum)) and
              type(self.longest) is int and (self.longest > 3 or not self.longest),
              "Use exact design constants")
        check(0 < self.relative < 1 and self.absolute >= 0 and self.minimum > 0,
              "Invalid error model")

    @property
    def start(self):
        return Q(1, self.longest) if self.longest else ZERO

    @property
    def end(self):
        return Q(1, 3)

    @property
    def rho(self):
        return (1+self.relative)/(1-self.relative)

    @property
    def offset(self):
        return (1+self.rho)*self.absolute/self.minimum

    def definition(self):
        return dict(layout=self.layout, radii_km=[str(r) for r in self.radii],
                    largest_length_km=self.longest or "unlimited",
                    minimum_km3=str(self.minimum), relative=str(self.relative),
                    absolute_cm=str(self.absolute), disk_km=str(DISK))


def roster():
    cases = {}
    for layout, length, rel, absolute in product(LAYOUTS, SCALES, RELATIVE, ABSOLUTE):
        name = f"{layout}-L{length or 'inf'}-e{rel}-a{absolute}"
        cases[name] = Survey(layout, LAYOUTS[layout], length, Q(rel), Q(absolute))
    check(len(cases) == 80, "Incomplete roster")
    return cases


def analytic_floor(survey):
    """Enclose the one-rate reporting floor on the specified design."""
    lo, hi = volume(survey.start)[0]
    a, b = damp(survey.start*survey.radii[0])
    check(a > 0, "Cannot resolve slowest atom at the innermost ring")
    return survey.rho + survey.offset*lo/b, survey.rho + survey.offset*hi/a


def law(survey, records):
    """Mass units are cm and rates are inverse km."""
    weights = [(read_number(b), read_number(m)) for b, m in records]
    check(weights and all(survey.start <= b <= survey.end and m >= 0 for b, m in weights),
          "Negative mass or unsupported rate")
    bulk = tuple(sum(m*volume(b)[0][i] for b, m in weights) for i in (0, 1))
    check(bulk[0] >= survey.minimum, "Volume floor not established")
    means = tuple(tuple(sum(m*damp(b*r)[i] for b, m in weights) for i in (0, 1))
                  for r in survey.radii)
    return bulk, means


def common_report(survey, means1, means2):
    """Construct one strictly checked shared report from two enclosed sets of means."""
    check(len(means1) == len(means2) == len(survey.radii), "Incomplete means")
    reports = []
    for first, second in zip(means1, means2, strict=True):
        lo = max(ZERO, (max(first[1], second[1])-survey.absolute)/(1+survey.relative))
        hi = (min(first[0], second[0])+survey.absolute)/(1-survey.relative)
        check(lo <= hi, "Unable to construct a common report")
        reports.append(str((lo+hi)/2))
    return reports


def admissible(survey, amounts, reports):
    check(len(amounts) == len(reports) == len(survey.radii), "Incomplete reports")
    for (lo, hi), y in zip(amounts, reports, strict=True):
        width = survey.relative*y+survey.absolute
        check(y >= 0 and y-width <= lo <= hi <= y+width, "Unverified report inequality")


def pair(survey, evidence):
    small, first = law(survey, evidence["smaller"])
    large, second = law(survey, evidence["larger"])
    reports = tuple(map(read_number, evidence["reports"]))
    for amounts in (first, second):
        admissible(survey, amounts, reports)
    check(large[0] > small[1], "Examples do not establish a difference")
    return large[0]/small[1], small, large, reports


def coefficients(survey, proposal):
    x = tuple(map(read_number, proposal["x"]))
    z = tuple(map(read_number, proposal["z"]))
    t = read_number(proposal["t"])
    check(len(x) == len(z) == len(survey.radii) and min(x+z) >= 0 and t >= survey.rho,
          "Invalid estimator coefficients")
    return x, z, t


def upper(survey, proposal):
    x, z, t = coefficients(survey, proposal)
    # Testing F*(1-H/t) rather than F*(t-H) multiplies the slack by 1/t > 0.
    rows = list(zip(survey.radii, x, z, strict=True))
    g = Slack(-1, tuple((r, a-survey.rho*b) for r, a, b in rows if a or b))
    h = Slack(1, tuple((r, (b-survey.rho*a)/t) for r, a, b in rows if a or b))
    proofs = dict(majorant=prove(survey, g), minorant=prove(survey, h))
    if all(p["status"] == "verified" for p in proofs.values()):
        return t+survey.offset*sum(x+z), proofs
    return None, proofs


def statistic(survey, proposal, reports):
    x, z, _ = coefficients(survey, proposal)
    check(len(reports) == len(x) and min(reports) >= 0, "Invalid reports")
    return sum((1+survey.relative)*(a-b)*y + survey.absolute*(a+survey.rho*b)
               for a, b, y in zip(x, z, reports, strict=True))


def enclosing(value, *, upward=False, root=False, digits=14):
    """Fixed-point decimal approximation with exact outward comparison."""
    check(value >= 0 and digits > 0, "Expected nonnegative value")
    scale = 10**digits
    target = value*scale**(2 if root else 1)
    n = isqrt(floor(target)) if root else floor(target)
    if upward and (n*n if root else n) < target:
        n += 1
    string = f"{n//scale}.{n%scale:0{digits}d}"
    back = Q(string)**(2 if root else 1)
    check((back >= value) if upward else (back <= value), "Incorrect directed display")
    return string


def audit(survey, record):
    """Rebuild each side independently. A failed witness gives no conclusion."""
    check(record["survey"] == survey.definition(), "Changed registered survey")
    approx = record.get("estimator")
    example = record.get("examples")
    floor_lo, floor_hi = analytic_floor(survey)
    result = dict(target=False, reporting_floor_lower=enclosing(floor_lo),
                  reporting_floor_upper=enclosing(floor_hi, upward=True))
    low = high = None
    if example is not None:
        try:
            low, small, large, reports = pair(survey, example)
        except ArithmeticError as exc:
            result["example_problem"] = str(exc)
        else:
            result.update(ratio_lower=enclosing(low), factor_lower=enclosing(low, root=True),
                          smaller_km3_upper=enclosing(small[1], upward=True),
                          larger_km3_lower=enclosing(large[0]))
    if approx is not None:
        try:
            high, result["proofs"] = upper(survey, approx)
        except ArithmeticError as exc:
            result["estimator_problem"] = str(exc)
        if high is not None:
            check(high >= floor_lo, "Certificate contradicts reporting floor")
            result.update(ratio_upper=enclosing(high, upward=True),
                          factor_upper=enclosing(high, upward=True, root=True))
    if low is not None and high is not None:
        check(low <= high, "Constructed pair contradicts estimator bound")
        u = statistic(survey, approx, reports)
        check(u >= large[1] and u <= high*small[0], "Statistic failed on verified reports")
        result.update(target=high <= PRECISION*low, spread_upper=enclosing(high/low, upward=True))
    return result


def nested(first, second):
    """True if all pairs allowed in first are admissible in second."""
    return (first.start >= second.start and first.minimum >= second.minimum
            and first.relative <= second.relative and first.absolute <= second.absolute
            and set(first.radii) >= set(second.radii))


def order(a, b):
    """Compare brackets assuming the former design imposes stronger constraints."""
    if "ratio_lower" in a and "ratio_upper" in b:
        check(Q(a["ratio_lower"]) <= Q(b["ratio_upper"]), "Contradictory nesting")
    if "ratio_upper" in a and "ratio_lower" in b:
        return "strict" if Q(a["ratio_upper"]) < Q(b["ratio_lower"]) else "overlap"
    return "unresolved"
