"""Independent rational check of the synthetic concentric-mixture example.

Uses determinants, Bernstein positivity, and integrated polynomial log
enclosures. The calculations never read the other verifier or its output.
"""

from fractions import Fraction as Q
from math import comb, factorial, isqrt, lcm

K = (1, 2, 5, 10, 64, 256)
BETA = Q(1, 20)
POINTS = (Q(5, 8), Q(13, 16), Q(15, 16))
TARGETS = (Q(1, 50), Q(2, 50), Q(4, 50))
VOLUME = tuple(Q(20 * k + 1, 20 * k * k) for k in K)


def vecdot(x, y):
    return sum(i * j for i, j in zip(x, y, strict=True))


def determinant(a):
    if len(a) == 1:
        return a[0][0]
    return sum(
        (-1) ** j * entry * determinant([r[:j] + r[j + 1 :] for r in a[1:]])
        for j, entry in enumerate(a[0])
        if entry
    )


def solve(rates, contour_constraints, m=None):
    """Cramer after clearing each row separately, using active rates only."""
    rhs = [Q(1)]
    rows = [[Q(1)] * len(rates)]
    if contour_constraints:
        rows.extend([u**k for k in rates] for u in POINTS)
        rhs.extend(TARGETS)
    if m is not None:
        rows.append([VOLUME[K.index(k)] for k in rates])
        rhs.append(m)
    assert len(rows) == len(rates)
    a, b = [], []
    for row, value in zip(rows, rhs, strict=True):
        d = lcm(*(v.denominator for v in [*row, value]))
        a.append([int(v * d) for v in row])
        b.append(int(value * d))
    d = determinant(a)
    assert d
    ans = {
        k: Q(determinant([r[:i] + [s] + r[i + 1 :] for r, s in zip(a, b)]), d) for i, k in enumerate(rates)
    }
    assert all(v > 0 for v in ans.values())
    assert all(vecdot(row, ans.values()) == v for row, v in zip(rows, rhs))
    return tuple(ans.get(k, Q(0)) for k in K)


def fields():
    f = solve((1, 5, 10, 256), True)
    m = vecdot(f, VOLUME)
    a = solve((2, 5, 10, 64, 256), True, m)
    g = solve((2, 256), False, m)
    b = tuple((4 * x + y) / 5 for x, y in zip(f, g))
    for w in (f, a, b, g):
        assert min(w) >= 0 and sum(w) == 1 and vecdot(w, VOLUME) == m
    return f, a, b, g, m


def integer_terms(w, offset=Q(0)):
    d = lcm(offset.denominator, *(v.denominator for v in w))
    terms = {k: int(d * v) for k, v in zip(K, w) if v}
    if offset:
        terms[0] = int(d * offset)
    return terms, d


def sign(terms, z):
    top = max(terms)
    n, d = z.as_integer_ratio()
    numer = sum(v * n**k * d ** (top - k) for k, v in terms.items())
    return (numer > 0) - (numer < 0)


def span(terms, a, b):
    l, h = Q(a), Q(b)
    s = sign(terms, l)
    assert s and sign(terms, h) == -s
    for _ in range(39):
        q = (h + l) / 2
        t = sign(terms, q)
        if not t:
            return q, q
        if t == s:
            l = q
        else:
            h = q
    return l, h


def bernstein(terms):
    """Return common positive multiple of the degree-n Bernstein coefficients."""
    n = max(terms)
    fac = [factorial(i) for i in range(n + 1)]
    # b_j=sum_{k<=j} c_k C(j,k)/C(n,k).
    out = [0] * (n + 1)
    for k, value in terms.items():
        scale = value * fac[k] * fac[n - k]
        for j in range(k, n + 1):
            out[j] += scale * comb(j, k)
    return out


def split(v):
    """Integer de Casteljau subdivision at 1/2. Both children scaled by 2^n."""
    left, right = [], []
    while v:
        left.append(v[0] << (len(v) - 1))
        right.append(v[-1] << (len(v) - 1))
        v = [x + y for x, y in zip(v, v[1:])]
    assert left[-1] == right[-1]
    return left, right[::-1]


def zero_intervals(v, a=Q(0), b=Q(1), depth=0):
    """Prove root-free by sign or uniqueness by strict monotonicity."""
    assert depth < 24 and v[0] and v[-1]
    if max(v) <= 0 or min(v) >= 0:
        return []
    if all(x <= y for x, y in zip(v, v[1:])) or all(x >= y for x, y in zip(v, v[1:])):
        assert v[0] * v[-1] < 0
        return [(a, b)]
    l, r = split(v)
    m = (a + b) / 2
    return zero_intervals(l, a, m, depth + 1) + zero_intervals(r, m, b, depth + 1)


def roots(terms, exact=()):
    """Remove z=0 and all known linear factors before Bernstein tests."""
    t = [terms.get(k, 0) for k in range(min(terms), max(terms) + 1)]
    for q in [Q(1), *exact]:
        # Divide by z-q exactly up to multiplication by a positive scalar.
        a = [Q(t[-1])]
        for v in t[-2:0:-1]:
            a.append(v + q * a[-1])
        assert t[0] + q * a[-1] == 0
        d = lcm(*(x.denominator for x in a))
        t = [int(d * x) for x in a[::-1]]
        assert sign(terms, q) == 0
    rem = {k: v for k, v in enumerate(t) if v}
    extra = zero_intervals(bernstein(rem))
    assert len(extra) == (0 if exact else 2)
    result = sorted([(q, q) for q in exact] + [span(rem, x, y) for x, y in extra])
    assert result[0][0] > Q(1, 8)
    return result


def slope_positive(v, depth=0):
    """Certify strict positivity on a closed interval, including its endpoints."""
    assert depth < 24
    if min(v) > 0:
        return 1
    left, right = split(v)
    return slope_positive(left, depth + 1) + slope_positive(right, depth + 1)


def slope_test(w):
    t, _ = integer_terms(w)
    # x <= (1-z)/z and (100 dx/dr)^2 = 40 [1-1/(1+x/20)^2].
    # Certify 32^2 (1+19z)^2 T^2 > 40 [(1+19z)^2 - 400z^2] U^2.
    # Here U=sum k w_k z^k. Remove z^(2 min K).
    weights = {}
    for i, a in t.items():
        for j, b in t.items():
            for l, m in enumerate((1, 38, 361)):
                n = i + j + l - 2 * min(t)
                value = a * b * (1024 * m - 40 * i * j * (m - 400 * int(l == 2)))
                weights[n] = weights.get(n, 0) + value
    return slope_positive(bernstein(weights))


# For z in [1/8,1], approximate -log z by a polynomial in 1-z.
N = 158
REST = Q(7, 8) ** (N + 1) * 8 / (N + 1)


def area(z):
    assert Q(1, 8) <= z <= 1
    x = sum((1 - z) ** i / i for i in range(1, N + 1))
    return x + x * x / 40, x + REST + (x + REST) ** 2 / 40


def contour(w):
    for t, z in zip(TARGETS, POINTS):
        lo, hi = span(integer_terms(w, -t)[0], Q(1, 8), Q(1))
        ref = area(z)
        est = (area(hi)[0], area(lo)[1])
        s, b = sorted((ref, est))
        assert s[-1] < b[0]
        iou = (s[0] / b[1], s[1] / b[0])

        def radius(p):
            fact = 10**10
            return Q(isqrt(int(p[0] * fact**2)), 10**8), Q(1 + isqrt(int(p[1] * fact**2)), 10**8)

        yield radius(ref), radius(est), iou


def primitive(terms, divisor):
    # Integrand in u=1-z is sum_k c_k(1-u)^(k-1) * (1+sum u^j/(20j)).
    g = [sum(v * comb(k - 1, j) for k, v in terms.items() if k > j) * (-1) ** j for j in range(max(terms))]
    d = 20 * lcm(*range(1, N + 1))
    h = [d] + [d // (20 * j) for j in range(1, N + 1)]
    prod = [0] * (len(g) + N)
    for i, x in enumerate(g):
        for j, y in enumerate(h):
            prod[i + j] += x * y
    l = lcm(*range(1, len(prod) + 1))
    poly = [0] + [v * (l // j) for j, v in enumerate(prod, 1)]

    def integral(z):
        a, b = (1 - z).as_integer_ratio()
        result, den = poly[-1], 1
        for c in poly[-2::-1]:
            den *= b
            result = result * a + den * c
        return Q(result, den * l * d * divisor)

    return integral


def discrepancy(w, m, exact=()):
    assert sum(map(abs, w)) <= 2
    assert sum(w) == vecdot(w, VOLUME) == 0
    terms, d = integer_terms(w)
    rr = roots(terms, exact)
    ant = primitive(terms, d)
    # Integral from 0 to each root is the opposite integral from that root
    # to one by equal totals. Only z >= 1/8 needs a log expansion.
    values = [0] + [ant((l + h) / 2) for l, h in rr] + [0]
    v = sum(abs(s - t) for s, t in zip(values, values[1:]))
    # Each interior primitive can change two adjacent differences.
    loss = 2 * sum(2 * BETA * REST + 3 * (h - l) for l, h in rr)
    return (v - loss) / (2 * m), (v + loss) / (2 * m)


def check(label, bounds, displayed, factor=1):
    y = Q(displayed)
    p = 10 ** len(displayed.split(".")[-1])
    a, b = [v * factor for v in bounds]
    assert y - Q(1, 2 * p) < a <= b < y + Q(1, 2 * p), (label, displayed)
    scale = 10**9
    print(label, "times 10^9 in", (a * scale) // 1, "to", -((-b * scale) // 1))


def pi_bounds():
    # atan(1/2)+atan(1/3)=pi/4 by tangent addition within (0,pi/2).
    lo = hi = Q(0)
    for t in (Q(1, 2), Q(1, 3)):
        s = sum((-1) ** i * t ** (2 * i + 1) / (2 * i + 1) for i in range(32))
        lo += 4 * s
        hi += 4 * (s + t**65 / 65)
    return lo, hi


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    f, a, b, g, m = fields()
    assert Q(4 * 24**2, 100**4) / (1 + Q(24**2, 10 * 100**2)) > Q(47, 10000) ** 2
    print("Bernstein intervals certifying radial upper slopes", *(slope_test(w) for w in (f, a, b, g)))
    for (x, y, i), labels in zip(
        contour(b),
        (("68.958", "73.033", "0.89153"), ("45.686", "47.556", "0.92288"), ("25.425", "24.347", "0.91698")),
        strict=True,
    ):
        for name, r, t in zip(("Reference radius", "B radius", "IoU"), (x, y, i), labels):
            check(name, r, t)
    da = discrepancy(tuple(x - y for x, y in zip(f, a)), m, POINTS)
    db = discrepancy(tuple(x - y for x, y in zip(f, b)), m)
    check("A discrepancy percent", da, "21.20", 100)
    check("B discrepancy percent", db, "3.11", 100)
    check("Ratio", (da[0] / db[1], da[1] / db[0]), "6.82")
    check("Volume km^3", tuple(5 * m * p for p in pi_bounds()), "0.688")
    print("All independent mixture checks passed")


if __name__ == "__main__":
    main()
