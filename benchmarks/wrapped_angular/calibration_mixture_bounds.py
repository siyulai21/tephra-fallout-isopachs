"""Continuous-rate exponential-mixture witnesses, verified without a solver.

Ring positions and readings are exact decimal inputs. Endpoints use directed
decimal arithmetic and closed rational rate intervals. The only elementary
function called by the verifier is the correctly rounded Decimal exponential,
widened by one neighboring decimal in each direction.
"""

from dataclasses import dataclass
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256


PRECISION = 64
DOWN = Context(prec=PRECISION, rounding=ROUND_FLOOR)
UP = Context(prec=PRECISION, rounding=ROUND_CEILING)
NEAREST = Context(prec=PRECISION)
ZERO, ONE = Decimal(0), Decimal(1)
DISK = Decimal("12742.014361836948")
PI_LO = Decimal("3.141592653589793238462643383279502884197169399375105820974944592")
PI_HI = Decimal("3.141592653589793238462643383279502884197169399375105820974944593")
C_LO, C_HI = DOWN.multiply(PI_LO, Decimal("2e-5")), UP.multiply(PI_HI, Decimal("2e-5"))
D2 = UP.multiply(DISK, DISK)  # Exact, with fewer than 40 significant digits.
D4_OVER_4 = UP.divide(UP.multiply(D2, D2), Decimal(4))
MAX_DEPTH, MAX_SEGMENTS = 80, 100_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, digits=50):
    """A finite canonical input. Never round through a binary float."""
    require(isinstance(value, (str, int, Decimal)), "Use strings for decimal inputs")
    value = Decimal(value)
    require(value.is_finite() and len(value.as_tuple().digits) <= digits, "Nonfinite or long decimal")
    return value


def ratio(value, rounding):
    """One-sided enclosure of an exact rational."""
    return rounding.divide(Decimal(value.numerator), Decimal(value.denominator))


@lru_cache(maxsize=16_384)
def rate(beta):
    require(isinstance(beta, Fraction) and 0 <= beta <= Fraction(1, 3), "Bad rate")
    return ratio(beta, DOWN), ratio(beta, UP)


@lru_cache(maxsize=65_536)
def thinning(beta, radius):
    """Enclose exp(−rβ) for nonnegative radius r and exact rational rate β."""
    require(ZERO <= radius <= DISK, "Bad radius")
    if beta == 0 or radius == ZERO:
        return ONE, ONE
    a, b = rate(beta)
    left = UP.multiply(b, radius).copy_negate()
    right = DOWN.multiply(a, radius).copy_negate()
    low = DOWN.next_minus(NEAREST.exp(left))
    high = UP.next_plus(NEAREST.exp(right))
    require(low > ZERO, "Unresolved positive exponential")
    return low, min(ONE, high)


@lru_cache(maxsize=16_384)
def volume(beta):
    """Bulk km³ from one cm at the vent. Use the finite-disk limit near zero."""
    a, b = rate(beta)
    small, large = thinning(beta, DISK)
    if b < Decimal("1e-30"):
        # Pointwise exp(−Dβ) ≤ exp(−rβ) ≤ 1. This includes the exact zero-rate limit.
        return (DOWN.multiply(C_LO, DOWN.multiply(small, DOWN.divide(D2, Decimal(2)))),
                UP.multiply(C_HI, UP.divide(D2, Decimal(2))))
    lo = DOWN.subtract(ONE, UP.multiply(large, UP.add(ONE, UP.multiply(b, DISK))))
    hi = UP.subtract(ONE, DOWN.multiply(small, DOWN.add(ONE, DOWN.multiply(a, DISK))))
    require(ZERO < lo <= hi, "Unresolved disk normalizer")
    return (DOWN.divide(DOWN.multiply(C_LO, lo), UP.multiply(b, b)),
            UP.divide(UP.multiply(C_HI, hi), DOWN.multiply(a, a)))


@lru_cache(maxsize=16_384)
def volume_curvature(beta):
    """Upper bound for F'' on the entire interval to the right of beta."""
    a = rate(beta)[0]
    radial = D4_OVER_4
    if a > ZERO:
        a2 = DOWN.multiply(a, a)
        radial = min(radial, UP.divide(Decimal(6), DOWN.multiply(a2, a2)))
    return UP.multiply(C_HI, radial)


@dataclass(frozen=True)
class Problem:
    radii: tuple
    targets: tuple
    tolerance: Decimal
    longest: int  # Zero denotes no finite upper limit.

    @classmethod
    def parse(cls, radii, targets, tolerance, longest):
        return cls(tuple(number(r, 24) for r in radii), tuple(number(t, 24) for t in targets),
                   number(tolerance, 12), longest)

    def __post_init__(self):
        require(len(self.radii) == len(self.targets) and len(self.radii) > 0, "Missing ring")
        require(all(ZERO < r <= DISK for r in self.radii)
                and all(u < v for u, v in zip(self.radii, self.radii[1:])), "Radii must increase")
        require(all(x > ZERO for x in self.targets), "Positive means required")
        require(ZERO <= self.tolerance < ONE, "Bad tolerance")
        require(type(self.longest) is int and (self.longest == 0 or self.longest > 3), "Bad scale limit")

    @property
    def domain(self):
        return (Fraction(1, self.longest) if self.longest else Fraction(0)), Fraction(1, 3)

    @property
    def intervals(self):
        # Bound the exact requested intervals outward for dual tests.
        a = DOWN.subtract(ONE, self.tolerance)
        b = UP.add(ONE, self.tolerance)
        return tuple((DOWN.multiply(a, t), UP.multiply(b, t)) for t in self.targets)

    @property
    def inward(self):
        # Reverse rounding for checking the constraints on each attainable example.
        a = UP.subtract(ONE, self.tolerance)
        b = DOWN.add(ONE, self.tolerance)
        return tuple((UP.multiply(a, t), DOWN.multiply(b, t)) for t in self.targets)


def primal(problem, atoms):
    """Enclose every reported ring and the objective of a proposed atomic measure."""
    lo = [ZERO]*(len(problem.radii)+1)
    hi = lo.copy()
    left, right = problem.domain
    for beta, amount in atoms:
        beta = Fraction(beta)
        w = number(amount)
        require(left <= beta <= right and w >= ZERO, "Atom outside the allowed support or negative")
        values = [thinning(beta, r) for r in problem.radii]+[volume(beta)]
        for k, (a, b) in enumerate(values):
            lo[k] = DOWN.add(lo[k], DOWN.multiply(w, a))
            hi[k] = UP.add(hi[k], UP.multiply(w, b))
    worst = min(min(DOWN.subtract(a, l), DOWN.subtract(h, b))
                for a, b, (l, h) in zip(lo[:-1], hi[:-1], problem.inward, strict=True))
    return dict(feasible=worst >= ZERO, margin_cm=str(worst), volume_low=str(lo[-1]),
                volume_high=str(hi[-1]), atoms=len(atoms))


def objective(problem, coefficients, upper):
    """Outward value of the signed linear combination of the reported ring intervals."""
    result = ZERO
    rounding = UP if upper else DOWN
    for c, (low, high) in zip(coefficients, problem.intervals, strict=True):
        t = high if (c >= ZERO) == upper else low
        result = rounding.add(result, rounding.multiply(c, t))
    return result


class Slack:
    """A pointwise lower bound for a dual inequality and a rightward curvature ceiling."""

    def __init__(self, problem, kind, coefficients):
        require(kind in ("minimum", "maximum", "exclude"), "Bad witness type")
        self.multiplier = {"minimum": 1, "maximum": -1, "exclude": 0}[kind]
        radii = problem.radii
        if kind == "exclude":
            # The shift must be exact to certify the same separating inequality.
            shifted = tuple(DOWN.subtract(r, radii[0]) for r in radii)
            require(all(u == UP.subtract(r, radii[0]) for u, r in zip(shifted, radii, strict=True)),
                    "Inexact radius difference")
            radii = shifted
        terms = []
        for r, c in zip(radii, coefficients, strict=True):
            d = c if kind == "maximum" else c.copy_negate()
            # Only positive curvature terms are needed for the chord remainder.
            curvature = UP.multiply(d, UP.multiply(r, r)) if d > ZERO else ZERO
            terms.append((r, d, curvature))
        self.terms = tuple(terms)

    def __call__(self, beta):
        if self.multiplier == 1:
            value, curvature = volume(beta)[0], volume_curvature(beta)
        elif self.multiplier == -1:
            value, curvature = volume(beta)[1].copy_negate(), ZERO
        else:
            value, curvature = ZERO, ZERO
        for r, c, scale in self.terms:
            low, high = thinning(beta, r)
            value = DOWN.add(value, DOWN.multiply(c, low if c >= ZERO else high))
            if scale > ZERO:
                curvature = UP.add(curvature, UP.multiply(scale, high))
        return value, curvature


def witness(problem, kind, raw, *, max_depth=MAX_DEPTH, max_segments=MAX_SEGMENTS):
    """Validate the entire closed rate interval by a deterministic binary partition."""
    coefficients = tuple(number(item) for item in raw)
    amount = objective(problem, coefficients, kind == "maximum")
    function = Slack(problem, kind, coefficients)
    a, b = problem.domain
    stack = [(a, b, function(a), function(b), 0)]
    leaves = depth = segments = 0
    signature = sha256()
    worst = Decimal("Infinity")
    covered = a
    status = "verified"
    while stack:
        if segments >= max_segments:
            status = "budget"
            break
        left, right, start, end, level = stack.pop()
        segments += 1
        depth = max(depth, level)
        endpoint = min(start[0], end[0])
        if endpoint < ZERO:
            status = "endpoint"
            break
        width = ratio(right-left, UP)
        loss = UP.divide(UP.multiply(start[1], UP.multiply(width, width)), Decimal(8))
        gap = DOWN.subtract(endpoint, loss)
        if gap >= ZERO:
            require(left == covered and right > left, "Partition has a gap")
            covered = right
            leaves += 1
            worst = min(worst, gap)
            signature.update(f"{left}|{right}|{gap}\n".encode("ascii"))
        elif level == max_depth:
            status = "depth"
            break
        else:
            mid = (left+right)/2
            center = function(mid)
            stack.append((mid, right, center, end, level+1))
            stack.append((left, mid, start, center, level+1))
    if status == "verified":
        require(covered == b and segments == 2*leaves-1, "Incomplete coverage")
        if kind == "exclude" and amount <= ZERO:
            status = "nonpositive"
    return dict(status=status, objective=str(amount), segments=segments, depth=depth, leaves=leaves,
                leaves_sha256=signature.hexdigest(), slack=str(worst) if leaves else None)
