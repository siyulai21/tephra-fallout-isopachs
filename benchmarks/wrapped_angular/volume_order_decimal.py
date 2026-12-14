"""Independent arithmetic cross-check, no volume_order.py import.

Check the 24 nominal boxes for all finite disk diameters >=12000. On a
separate partition use a conservative positive termwise numerator, divided
by the lower weighting sum. All slack is ample relative to decimal rounding.
"""

from decimal import Decimal as D, Context, ROUND_CEILING, ROUND_FLOOR, localcontext
from functools import lru_cache
import json
from pathlib import Path


def require(condition):
    if not condition:
        raise ArithmeticError("bound")


lo = Context(prec=55, rounding=ROUND_FLOOR)
hi = Context(prec=55, rounding=ROUND_CEILING)
decimal = Context(prec=55)
plo, phi = D("3.14159265358979323846"), D("3.14159265358979323847")
source = Path(__file__).resolve().parents[2] / Path(
    "comparisons/wrapped-angular-covariance/volume-prior/order.json"
)


def read_bands():
    q = json.loads(source.read_text())
    bands = q["centre_enclosures"]
    require(len(bands) == 24 and q["grid"] == 1000)

    for (u, v), (s, l) in zip(
        bands, ((s, l) for s in (3, 12, 48, 192) for l in (30, 100, 300, 1000, 3000, 10000)), strict=True
    ):
        # q_D≥12000 is sufficient. Compare directly in volume units.
        exponential = hi.next_plus(decimal.exp(hi.divide(D(s - 12000), D(l))))
        fraction = hi.multiply(exponential, hi.divide(D(s), D(12000)))
        left = lo.multiply(
            plo, lo.multiply(lo.subtract(D(1), fraction), lo.divide(D(s * s * l), D((s + l) * 500)))
        )
        right = hi.multiply(phi, hi.divide(D(s * s * l), D((s + l) * 500)))
        require(
            hi.next_plus(decimal.exp(D(u) / 1000)) < left <= right < lo.next_minus(decimal.exp(D(v) / 1000))
        )

    return bands


@lru_cache(None)
def weights(dx):
    exact = -D(dx**2) / D(32000000)
    w = decimal.exp(exact)
    return lo.next_minus(w), hi.next_plus(w)


def check(bands, a, b, c=None):
    low, high = [], []
    for x, y in bands:
        low.append(weights(max(abs(a - y), abs(b - x)))[0])
        high.append(weights(max(x - b, a - y, 0))[1])
    if c is None:
        c = round(sum((x + y) * float(w) for (x, y), w in zip(bands, low)) / (2 * sum(map(float, low))))
    numerator, denominator = D(0), D(0)
    for (x, y), l, h in zip(bands, low, high, strict=True):
        numerator = hi.add(numerator, hi.multiply(h, D(max((x - c) ** 2, (y - c) ** 2))))
        denominator = lo.add(denominator, l)
    return hi.divide(numerator, lo.multiply(denominator, D(1000000))), c, a, b


def replay():
    # Only the choice of anchor uses approximate floats. Any integer anchor works.
    results = []
    with localcontext(decimal):
        bands = read_bands()
        for step in [100, 50, 25]:
            outputs = [check(bands, a, a + step) for a in range(-8000, 10000, step)]
            tails = [check(bands, -8000, -8000, -3000), check(bands, 10000, 10000, 5500)]
            worst = max(outputs + tails)
            results.append((step, *worst, tails[0][0], tails[1][0]))
            if step <= 50:
                require(worst[0] < D(7))
    return results


if __name__ == "__main__":
    print("step max_moment anchor left right left_tail right_tail")
    for row in replay():
        print(*row)
