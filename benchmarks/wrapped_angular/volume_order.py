"""Exact curvature certificates for the 24-centre log-volume mixture.

Run directly with Python -IS. No field data, numerical libraries or model code
are needed. Tests separately check the correspondence to the implemented law.
"""

import argparse
from fractions import Fraction as Q
from functools import lru_cache
from itertools import accumulate
import json
from math import factorial
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "comparisons/wrapped-angular-covariance/volume-prior/order.json"
SCALE = (3, 12, 48, 192)
REACH = (30, 100, 300, 1000, 3000, 10000)
# Rounded outwards in twentieths of one log unit.
GROUPS = ((-60, -56), (-10, 0), (34, 54), (68, 110))
GRID = 1000
UNIT = 10**12


def check(condition, message):
    if not condition:
        raise ArithmeticError(message)


def pi_bounds():
    """Enclose pi by Machin's formula and alternating series bounds."""

    def atan(k):
        partial = sum(Q((-1) ** n, (2 * n + 1) * k ** (2 * n + 1)) for n in range(4))
        return partial, partial + Q(1, 9 * k**9)

    a, b = atan(5)
    c, d = atan(239)
    lower, upper = 16 * a - 4 * d, 16 * b - 4 * c
    check(Q(157, 50) < lower <= upper < Q(22, 7), "pi")
    return lower, upper


@lru_cache(maxsize=512)
def exponential(x, degree=22):
    """Taylor series through degree followed by a geometric tail enclosure."""
    x = Q(x)
    if x < 0:
        lo, hi = exponential(-x, degree)
        return 1 / hi, 1 / lo
    if x >= degree + 2:
        raise ValueError("Taylor tail needs a ratio below one")
    lo = sum(x**n / factorial(n) for n in range(degree + 1))
    hi = lo + x ** (degree + 1) / factorial(degree + 1) / (1 - x / (degree + 2))
    return lo, hi


def registered():
    """Proposed global second moments with no dependence on field outcomes."""
    pi_bounds()
    for s, (a, b) in zip(SCALE, GROUPS, strict=True):
        c = Q(s * s, 500)
        lower = Q(157, 50) * c * (1 - Q(s, 12000))
        upper = Q(22, 7) * c
        check(exponential(Q(a, 20))[1] < lower / (1 + Q(s, 30)), "lower centre")
        check(exponential(Q(b, 20))[0] > upper, "upper centre")
        if s in (48, 192):
            extra = Q(22 if s == 48 else 43, 10)
            check(exponential(extra)[1] < lower / (1 + Q(s, 100)), "long reach")
    # In the middle twelve, |mu-c| <= 2 and |x-mu| <= 6.
    check(exponential(Q(-36, 32))[0] > Q(1, 4), "middle weights")
    central = 12 * (16 - 2**2) * Q(1, 4) - 12 * (Q(17, 4) ** 2 - 16)
    peak = Q(36, 5)
    check(32 * exponential(Q(-3, 2))[1] < peak, "maximum positive term")

    def deficit(r):
        return (16 - r * r) * (1 - r * r / 32)

    left = 6 * deficit(Q(1, 5)) - 12 * peak
    right = sum(n * deficit(Q(r, 10)) for n, r in [(1, 21), (5, 12), (1, 38), (5, 33)]) - 12 * peak
    return {"left": left, "central": central, "right": right}


def layer_cake():
    """Independent unimodal-weight check, applicable to all centres in the four boxes."""
    boxes = [item for item in GROUPS for _ in REACH]
    count = 0
    results = []
    for g, c in enumerate((5, 15, 35, 45)):
        losses = [max((a - c) ** 2, (b - c) ** 2) for a, b in boxes]
        prefix = list(accumulate(losses, initial=0))
        worst = Q(0)
        for peak in range(6 * g, 6 * g + 6):
            for left in range(peak + 1):
                for stop in range(peak + 1, len(boxes) + 1):
                    loss = Q(prefix[stop] - prefix[left], 400 * (stop - left))
                    worst = max(worst, loss)
                    count += 1
        results.append(worst)
    return count, results


def log_bracket(x):
    """Consecutive grid points whose exponential bounds straddle x."""
    a, b = -6 * GRID, 6 * GRID
    while b - a > 1:
        m = (a + b) // 2
        if exponential(Q(m, GRID))[1] < x:
            a = m
        else:
            b = m
    check(exponential(Q(a, GRID))[1] < x < exponential(Q(b, GRID))[0], "log enclosure")
    return a, b


def boxes():
    """Enclose individual centres in thousandths. Any disk diameter >= 12000 km works."""
    plo, phi = pi_bounds()
    for s in SCALE:
        for length in REACH:
            y = Q(12000 - s, length)
            base = Q(s * s * length, 500 * (length + s))
            # Truncate the positive series to bound exp(-y) from above.
            rim = 1 - Q(s, 12000) / sum(y**n / factorial(n) for n in range(9))
            yield log_bracket(plo * base * rim)[0], log_bracket(phi * base)[1]


@lru_cache(maxsize=10000)
def weight(distance):
    """Lower and upper integer bounds in UNITs on exp(-(distance/GRID)^2/32)."""
    if not isinstance(distance, int) or distance < 0:
        raise ValueError("Integer distance in grid units required")
    steps = 18
    top = distance**2
    bottom = 32 * GRID**2 * (1 << steps)
    check(top < bottom, "nonnegative base")
    # (1-y/n)^n <= exp(-y) <= (1+y/n)^(-n), n a power of two.
    lo = (bottom - top) * UNIT // bottom
    hi = -((-bottom * UNIT) // (bottom + top))
    for _ in range(steps):
        lo = lo * lo // UNIT
        hi = -((-hi * hi) // UNIT)
    check(0 < lo <= hi <= UNIT, "weight enclosure")
    return lo, hi


def slack(centres, left, right, c=None):
    """Upper-bound sum w_i*((mu_i-c)^2-7) on a closed interval in grid units."""
    bands = []
    for a, b in centres:
        nearest = max(left - b, a - right, 0)
        farthest = max(right - a, b - left)
        bands.append((weight(farthest)[0], weight(nearest)[1]))
    if c is None:
        # Any fixed integer c is valid. This approximately centres the proposal.
        c = sum((a + b) * (u + v) for (a, b), (u, v) in zip(centres, bands, strict=True)) // (
            2 * sum(u + v for u, v in bands)
        )
    bound = 0
    for (a, b), (lo, hi) in zip(centres, bands, strict=True):
        term = max((a - c) ** 2, (b - c) ** 2) - 7 * GRID**2
        bound += max(term * lo, term * hi)
    return Q(-bound, UNIT * GRID**2), c


def certificate():
    margins = registered()
    blocks, losses = layer_cake()
    centres = list(boxes())
    first, last, step = -8 * GRID, 10 * GRID, GRID // 10
    intervals = [(*slack(centres, x, x + step), x) for x in range(first, last, step)]
    margin, c, x = min(intervals)
    left = slack(centres, first, first, -3 * GRID)[0]
    right = slack(centres, last, last, 11 * GRID // 2)[0]
    return dict(
        registered_margins={k: str(v) for k, v in margins.items()},
        layer_blocks=blocks,
        layer_maxima=list(map(str, losses)),
        grid=GRID,
        centre_enclosures=centres,
        intervals=len(intervals),
        closest_interval=[x, x + step],
        closest_c=c,
        slack={k: str(v) for k, v in (("left", left), ("central", margin), ("right", right))},
        passes=dict(
            registered=min(margins.values()) >= 8,
            layer=max(losses) < 13,
            refined=min(margin, left, right) > 0,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = certificate()
    body = json.dumps(result, indent=2) + "\n"
    if args.verify:
        check(OUT.read_bytes() == body.encode(), "certificate differs")
        print("Matched all three moment calculations.")
    else:
        print(body, end="")
    check(all(result["passes"].values()), "At least one curvature bound failed")


if __name__ == "__main__":
    main()
