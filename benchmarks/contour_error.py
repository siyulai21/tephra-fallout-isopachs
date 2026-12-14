"""Exact verification of three manufactured concentric fields.

The rational coefficients are solved anew. The exact logarithm enclosures,
Descartes root counts and interval sums certify the reported comparisons.
Only the Python standard library is used. No observations enter this script.
"""

from fractions import Fraction as Q
from math import isqrt, lcm

K = (1, 2, 5, 10, 64, 256)
BETA = Q(1, 20)
L = 100  # km
H = 50  # cm
T = (1, 2, 4)  # cm
U = (Q(5, 8), Q(13, 16), Q(15, 16))
AIMS = tuple(Q(t, H) for t in T)
ONE = Q(1)
ZERO = Q(0)
W = tuple(Q(1, k) + BETA / k**2 for k in K)
EPS = Q(1, 5)


def solve(rows):
    matrix = [list(map(Q, row)) for row in rows]
    n = len(matrix)
    for j in range(n):
        r = next(i for i in range(j, n) if matrix[i][j])
        matrix[j], matrix[r] = matrix[r], matrix[j]
        pivot = matrix[j][j]
        matrix[j] = [v / pivot for v in matrix[j]]
        for i in range(n):
            if i != j:
                matrix[i] = [u - matrix[i][j] * v for u, v in zip(matrix[i], matrix[j])]
    assert all(row[:-1] == [Q(i == j) for j in range(n)] for i, row in enumerate(matrix))
    return tuple(row[-1] for row in matrix)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def powers(z):
    return tuple(z**k for k in K)


def profile(w, z):
    return dot(w, powers(z))


def subtract(v, w):
    return tuple(a - b for a, b in zip(v, w, strict=True))


def mixture(p, q, t):
    return tuple((1 - t) * a + t * b for a, b in zip(p, q, strict=True))


def fields():
    # F uses four rates and fixes the three levels plus its peak.
    constraints = [[*powers(z), t] for z, t in zip(U, AIMS, strict=True)]
    constraints.append([1] * (len(K) + 1))

    def zero(k):
        return [int(i == k) for i in K] + [0]

    f = solve([*constraints, zero(2), zero(64)])
    m = dot(f, W)
    # A has the same levels, peak and total, with the slowest term omitted.
    a = solve([*constraints, zero(1), [*W, m]])
    # G has the same total and peak using just rates 2 and 256.
    c = (m - W[-1]) / (W[1] - W[-1])
    g = (ZERO, c, ZERO, ZERO, ZERO, 1 - c)
    b = mixture(f, g, EPS)
    for v in (f, a, b, g):
        assert min(v) >= 0 and sum(v) == 1 and dot(v, W) == m
    for v in (f, a):
        assert tuple(profile(v, z) for z in U) == AIMS
    assert all(profile(g, z) != y for z, y in zip(U, AIMS))
    return f, a, b, g, m


def log_series(z):
    # For 1/2 <= z <= 1, -log z = 2 atanh((1-z)/(1+z)).
    assert Q(1, 2) <= z <= 1
    t = (1 - z) / (1 + z)
    n = 23
    lo = 2 * sum(t ** (2 * j + 1) / (2 * j + 1) for j in range(n))
    return lo, lo + 2 * t ** (2 * n + 1) / ((2 * n + 1) * (1 - t**2))


def neglog(z):
    assert 0 < z <= 1
    n = 0
    while z < Q(1, 2):
        z *= 2
        n += 1
    a, b = log_series(z)
    c, d = log_series(Q(1, 2))
    return a + n * c, b + n * d


def sign_evaluator(w, target=ZERO):
    # Integer evaluation prevents denominator blowup during bisection.
    denominator = lcm(target.denominator, *(p.denominator for p in w))
    coeff = [int(p * denominator) for p in w]
    q = int(target * denominator)
    degree = K[-1]

    def sign(z):
        n, d = z.numerator, z.denominator
        h = sum(c * n**k * d ** (degree - k) for c, k in zip(coeff, K)) - q * d**degree
        return (h > 0) - (h < 0)

    return sign


def isolate(fn, lo, hi):
    s = fn(lo)
    assert s and fn(hi) == -s
    for _ in range(58):
        mid = (lo + hi) / 2
        v = fn(mid)
        if not v:
            return mid, mid
        if v == s:
            lo = mid
        else:
            hi = mid
    return lo, hi


def variations(w):
    signs = [p > 0 for p in w if p]
    return sum(x != y for x, y in zip(signs, signs[1:]))


def primitive(w, root):
    # Signed outer volume in units pi*L^2*H. The independent variable
    # z = exp(-x) increases toward the vent. For each k, the primitive
    # from 0 to z is z^k [(1-beta log z)/k + beta/k^2].
    lo, hi = root
    if hi == 0:
        return ZERO, ZERO
    assert lo > 0
    u, v = neglog(lo)[0], neglog(hi)[1]
    left = right = ZERO
    for c, k, m in zip(w, K, W):
        lower = lo**k * (m + BETA * u / k)
        upper = hi**k * (m + BETA * v / k)
        assert lower <= upper
        left += min(c * lower, c * upper)
        right += max(c * lower, c * upper)
    return left, right


def error(w, m, roots):
    # Descartes' rule counts all positive roots including the vent at z=1.
    assert variations(w) == len(roots) + 1
    assert sum(w) == 0 and dot(w, W) == 0
    assert all(r < s for (_, r), (s, _) in zip(roots, roots[1:]))
    assert all(0 < l <= r < 1 for l, r in roots)
    fn = sign_evaluator(w)
    for a, b in roots:
        assert (a == b and fn(a) == 0) or (a < b and fn(a) * fn(b) == -1)
    values = [primitive(w, point) for point in [(ZERO, ZERO), *roots, (ONE, ONE)]]
    lower = upper = ZERO
    for (a, b), (c, d) in zip(values, values[1:]):
        l, h = c - b, d - a
        assert l > 0 or h < 0
        lower += min(abs(l), abs(h))
        upper += max(abs(l), abs(h))
    return lower / (2 * m), upper / (2 * m)


def area(r):
    def transform(x):
        return x + BETA * x * x / 2

    return transform(neglog(r[1])[0]), transform(neglog(r[0])[1])


def rad(r):
    # Radius in km.
    c = 10**15
    a, b = area(r)
    return (Q(isqrt(a * L**2 * c**2 // 1), c), Q(isqrt(b * L**2 * c**2 // 1) + 1, c))


def iou(a, b):
    s, t = area(a), area(b)
    if s[0] > t[1]:
        s, t = t, s
    assert s[1] < t[0]
    return s[0] / t[1], s[1] / t[0]


def slope_certificate(w):
    # Weighted rate is nondecreasing in z, while dx/dr increases outward.
    # At z >= low > 0, x <= (1-low)/low. In all cases (L dx/dr)^2 <= 2/beta.
    # Use rational brackets covering the entire positive half-line.
    scale = 2**15
    n = 1
    grid = [ONE]
    while n < scale:
        grid.append(1 - Q(n, scale))
        n = (n * 9 + 7) // 8
    grid.append(ZERO)
    upper = ZERO
    for hi, lo in zip(grid, grid[1:]):
        rate = dot([p * k for p, k in zip(w, K)], powers(hi)) / profile(w, hi)
        dx2 = min(2 / BETA, 4 * (1 - lo) / lo) if lo else 2 / BETA
        upper = max(upper, rate**2 * dx2 / L**2)
    assert upper < Q(8, 25) ** 2
    return len(grid) - 1


def display(bounds, n=9):
    a, b = bounds
    c = 10**n
    assert 0 <= a <= b

    def dec(v):
        return f"{v // c}.{v % c:0{n}d}"

    return f"[{dec((c * a) // 1)}, {dec(-((-c * b) // 1))}]"


def signed_bands(f, a, m):
    """Signed volume fractions of A minus F, in order from thin to thick."""
    cuts = [ZERO, *U, ONE]
    diff = subtract(a, f)
    for s, t in zip(cuts, cuts[1:]):
        low = primitive(diff, (s, s))
        high = primitive(diff, (t, t))
        yield (high[0] - low[1]) / m, (high[1] - low[0]) / m


def comparisons(f, a, b, m):
    """Certified errors as intervals. F and B share the same peak and volume."""
    da = error(subtract(f, a), m, [(z, z) for z in U])
    signed = subtract(f, b)
    eq = sign_evaluator(signed)
    roots = [isolate(eq, Q(1, 8), U[0]), isolate(eq, U[0], U[-1])]
    db = error(signed, m, roots)
    return da, db


def boundaries(b):
    """Enclose the three exact crossings shared by F and A, with B as a contrast."""
    for level, z, target in zip(T, U, AIMS, strict=True):
        p = (z, z)
        q = isolate(sign_evaluator(b, target), Q(1, 4), ONE)
        yield level, rad(p), rad(q), iou(p, q)


def extra_levels(f, a, b):
    """Additional levels chosen after seeing the three-level example."""
    for t in (Q(1, 2), 8, 16, 32):
        roots = [isolate(sign_evaluator(w, Q(t, H)), Q(1, 64), ONE) for w in (f, a, b)]
        yield t, iou(roots[0], roots[1]), iou(roots[0], roots[2])


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    f, a, b, g, m = fields()
    print("Solved rates", *K)
    for label, v in zip("FABG", (f, a, b, g)):
        print(label, "weights (rounded)", *(f"{float(t):.10f}" for t in v))
    print("Exact constraints passed for nonnegativity, peak, totals and common crossings.")
    print("Normalized total", display((m, m), 12))
    print("Volume in km^3 divided by pi", display((5 * m, 5 * m), 12))
    # x = 2 r^2 / [L^2(1+sqrt(1+2 beta r^2/L^2))].
    # For r >= 24 km, dx/dr is at least its value there, and rate >= 1.
    slope_lo2 = Q(4 * 24**2, L**4) / (1 + 2 * BETA * Q(24**2, L**2))
    assert slope_lo2 > Q(47, 10000) ** 2
    for name, v in zip("FABG", (f, a, b, g)):
        print(name, "log slope < 0.32/km in", slope_certificate(v), "covering intervals")
    print("At r >= 24 km, all absolute log slopes exceed 0.0047/km.")
    for t, r, s, i in boundaries(b):
        assert r[0] > 24 and s[0] > 24
        assert Q(".89") < i[0] <= i[1] < Q(".93")
        print(
            f"{t} cm. F and A radius {display(r, 6)} km, B radius {display(s, 6)} km, B overlap {display(i)}"
        )
    da, db = comparisons(f, a, b, m)
    assert Q(".212") < da[0] <= da[1] < Q(".213")
    assert Q(".031") < db[0] <= db[1] < Q(".032")
    assert da[0] > Q("6.8") * db[1]
    print("D(A,F)", display(da, 12))
    print("D(B,F)", display(db, 12))
    print("Error ratio", display((da[0] / db[1], da[1] / db[0]), 9))
    print("A minus F, as a share of the common volume")
    bands = list(signed_bands(f, a, m))
    assert sum(lo for lo, hi in bands) <= 0 <= sum(hi for lo, hi in bands)
    for label, (lo, hi) in zip(("below 1", "1 to 2", "2 to 4", "4 and up"), bands, strict=True):
        assert lo > 0 or hi < 0
        print(label, "cm", "excess" if lo > 0 else "deficit", display((lo, hi) if lo > 0 else (-hi, -lo)))
    for level, u, v in extra_levels(f, a, b):
        assert u[1] < v[0]
        print(level, "cm follow-up. Overlap for A and B", display(u), display(v))
    print("All rational checks passed.")


if __name__ == "__main__":
    main()
