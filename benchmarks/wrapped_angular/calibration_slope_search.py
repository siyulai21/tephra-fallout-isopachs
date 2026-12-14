"""Propose switch positions under log-slope constraints by two scalar bisections.

Only the separately rounded rational inequalities in calibration_slopes
establish bounds. A sign of the Decimal objective is never used as evidence.
"""

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction as Q

from .calibration_tangent import DISK, check

PRECISION = 54
ROUNDS = 64
DIVISOR = 1 << ROUNDS


def decimal(x):
    return Decimal(x.numerator)/Decimal(x.denominator)


def area(b, r, length, *, before):
    """Integral of radius times a unit exponential, omitting the common 2π·10⁻⁵."""
    sign = -1 if before else 1
    if not b:
        return length*(r+sign*length/2)
    start = 1+b*r
    step = sign*b*length
    return sign*(start-(start+step)*(-step).exp())/(b*b)


def gap(r, width, slow, fast, rho, ratio, future):
    """Maximize one gap plus the best future value per unit height at its left end."""
    h = decimal(width)

    def derivative(i):
        u = h*i/DIVISOR
        high = area(fast, r+h, h-u, before=True)
        low = area(slow, r+h, u, before=True)
        return rho*high-ratio*low+future

    i, j = 0, DIVISOR
    if slow == fast or derivative(i) <= 0:
        which = i
    elif derivative(j) >= 0:
        which = j
    else:
        for _ in range(ROUNDS):
            middle = (i+j)//2
            if derivative(middle) > 0:
                i = middle
            else:
                j = middle
        check(i+1 == j, "Wrong inner search budget")
        which = i if abs(derivative(i)) <= abs(derivative(j)) else j
    switch = Q(width)*which/DIVISOR
    u = decimal(switch)
    q = (-slow*u-fast*(h-u)).exp()
    high = area(slow, r, u, before=False)
    low = area(fast, r, h-u, before=False)
    return rho*high-ratio*low+q*derivative(which), switch


def maximize(problem, ratio):
    """Maximum proposed difference for one trial ratio with first height normalized."""
    slow, fast, rho = map(decimal, (problem.slow, problem.fast, problem.rho))
    radii = list(map(decimal, problem.radii))
    last = radii[-1]
    right = decimal(DISK)-last
    value = rho*area(slow, last, right, before=False)-ratio*area(fast, last, right, before=False)
    switches = []
    for location, width in reversed(list(zip(radii[:-1], problem.gaps, strict=True))):
        value, switch = gap(location, width, slow, fast, rho, ratio, value)
        switches.append(str(switch))
    first = radii[0]
    value += rho*area(fast, first, first, before=True)-ratio*area(slow, first, first, before=True)
    check(value.is_finite(), "Nonfinite proposed value")
    return value, switches[::-1]


def search(problem, *, trace=None):
    """Keep all trial objectives, with their partitions, including endpoint trials."""
    if trace is None:
        trace = []
    check(isinstance(trace, list) and not trace, "Require an empty trace")
    with localcontext() as context:
        context.prec = PRECISION
        context.rounding = ROUND_HALF_EVEN
        slow, fast, rho = map(decimal, (problem.slow, problem.fast, problem.rho))
        r = decimal(problem.radii[0])
        width = decimal(DISK)-r
        high = area(fast, r, r, before=True)+area(slow, r, width, before=False)
        low = area(slow, r, r, before=True)+area(fast, r, width, before=False)
        a, b = rho, rho*high/low
        check(b.is_finite() and a <= b, "Invalid initial interval")
        for iteration in range(ROUNDS+2):
            trial = a if iteration == 0 else b if iteration == 1 else (a+b)/2
            value, switches = maximize(problem, trial)
            trace.append(dict(trial=str(trial), objective=str(value), switches=switches))
            if iteration >= 2:
                if value > 0:
                    a = trial
                else:
                    b = trial
    return trace
