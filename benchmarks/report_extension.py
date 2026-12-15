"""Sharp exchangeable extensions of a synthetic eight-site reporting law.

The first seven probabilities of simultaneous success are fixed. The eighth
is free. All certificates use exact arithmetic. Standard Python, no site data.
"""

from fractions import Fraction as F
from math import comb, factorial, prod
from typing import NamedTuple

N = 8
SUPPORT = tuple(F(i + 1, 10) for i in range(9))
WEIGHTS = tuple(F(10 - i, 54) for i in range(9))


def pattern(n, ones):
    """Probability of one particular word, before varying the last moment."""
    return sum(w * q**ones * (1 - q) ** (n - ones) for w, q in zip(WEIGHTS, SUPPORT, strict=True))


MOMENTS = tuple(pattern(j, j) for j in range(N + 1))
CELLS = tuple(pattern(N, j) for j in range(N + 1))


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


class Certificate(NamedTuple):
    """Sparse law for the number of successes in m exchangeable reports."""

    m: int
    upper: bool
    atoms: tuple[int, ...]
    masses: tuple[F, ...]
    shift: F


def falling(v):
    return factorial(N) * comb(v, N)


def monic(nodes, k):
    return prod(k - j for j in nodes)


def check(cert):
    """Check a primal distribution and the sign of its dual polynomial."""
    m, upper, nodes, masses, change = cert
    require(type(m) is int and m >= N and type(upper) is bool, "Invalid extension")
    require(len(nodes) == len(masses) == len(set(nodes)) == N, "Use eight distinct nodes")
    require(all(type(t) is int and 0 <= t <= m for t in nodes), "Invalid count")
    require(
        all(isinstance(v, F) and v >= 0 for v in masses) and isinstance(change, F), "Invalid mass or shift"
    )
    for r, mu in enumerate(MOMENTS):
        target = mu + change if r == N else mu
        value = sum(w * comb(t, r) for t, w in zip(nodes, masses, strict=True))
        require(value == comb(m, r) * target, "Incompatible factorial moment")
    for k in range(m + 1):
        s = monic(nodes, k)
        require(s <= 0 if upper else s >= 0, "Polynomial fails on the count grid")


def _pivot(nodes, weights, direction):
    """Move on nine integer nodes along a signed eighth divided difference."""
    h = {i: F(direction, monic([x for x in nodes if i != x], i)) for i in nodes}
    step, leave = min((weights[i] / (-h[i]), i) for i in nodes if h[i] < 0)
    for i in nodes:
        weights[i] += step * h[i]
    require(weights[leave] == 0, "Leaving mass")
    return leave


def extremum(m, upper):
    """Find one certificate. The check of optimality is independent of the search."""
    if type(m) is not int or m < N or type(upper) is not bool:
        raise ValueError("Use an integer m >= 8 and a Boolean upper")
    # The original mixture of binomials supplies a strictly feasible law.
    weights = [
        F(comb(m, k) * sum((10 - i) * (1 + i) ** k * (9 - i) ** (m - k) for i in range(9)), 54 * 10**m)
        for k in range(m + 1)
    ]
    direction = 1 if upper else -1
    # Eliminate one variable at a time before starting simplex pivots.
    basis = list(range(N))
    for k in range(N, m + 1):
        basis.append(k)
        basis.remove(_pivot(basis, weights, direction))
    while True:
        # Reduced cost is the scaled monic polynomial with roots at this basis.
        # Bland's rule for both entering and leaving variables, even at a zero step.
        enter = next((k for k in range(m + 1) if direction * monic(basis, k) > 0), None)
        if enter is None:
            break
        require(weights[enter] == 0, "Unexpected nonbasic mass")
        basis.append(enter)
        basis.remove(_pivot(basis, weights, direction))
    basis.sort()
    shift = sum(weights[j] * falling(j) for j in basis) / falling(m) - MOMENTS[N]
    result = Certificate(m, upper, tuple(basis), tuple(weights[j] for j in basis), shift)
    check(result)
    return result


def switches():
    """Ties for the success-versus-failure comparison after seven reports."""
    return tuple((CELLS[j + 1] - CELLS[j]) * (-1) ** j / 2 for j in range(N))


def extreme_layers(shift):
    """Numbers of positive reports giving at least seven errors under refitted modes."""
    if type(shift) not in (int, F):
        raise TypeError("Use a fraction")
    p = [c + (-1) ** j * shift for j, c in enumerate(CELLS)]
    if min(p) < 0:
        raise ValueError("Infeasible shift")
    modes = [p[j + 1] > p[j] for j in range(N)]
    hits = []
    for r in range(N + 1):
        # A positive site's other seven contain r-1 positives. A negative site's contain r.
        misses = r * (not modes[r - 1]) if r else 0
        if r < N:
            misses += (N - r) * modes[r]
        if misses >= N - 1:
            hits.append(r)
    return tuple(hits)


class Segment(NamedTuple):
    """Singleton threshold or open interval, with one-sided limiting probabilities."""

    left: F
    right: F
    layers: tuple[int, ...]
    start: F
    end: F


def adaptive_segments():
    """At a tie predict zero. Keep each tie separate from both side limits."""
    low, high = -min(CELLS[::2]), min(CELLS[1::2])
    knots = sorted({low, high, *[s for s in switches() if low < s < high]})

    def segment(a, b):
        idx = extreme_layers((a + b) / 2)

        def prob(t):
            return sum((comb(N, r) * (CELLS[r] + (-1) ** r * t) for r in idx), F())

        return Segment(a, b, idx, prob(a), prob(b))

    yield segment(low, low)
    for a, b in zip(knots[:-1], knots[1:], strict=True):
        yield segment(a, b)
        yield segment(b, b)


def mode_window():
    """Open range about zero giving the same unique held bit mode for all 7-bit inputs."""
    lower, upper = [], []
    for tie in switches():
        require(tie != 0, "A baseline conditional mode was tied")
        (lower if tie < 0 else upper).append(tie)
    return max(lower), min(upper)


def face_window():
    """Closed limits from all elementary two-bit nonnegative face determinants."""
    lower, upper = [-min(CELLS[::2])], [min(CELLS[1::2])]
    for j in range(N - 1):
        p, q, r = CELLS[j : j + 3]
        gradient = (-1) ** j * (p + 2 * q + r)
        tie = (q * q - p * r) / gradient
        (lower if gradient > 0 else upper).append(tie)
    return max(lower), min(upper)


def support_window():
    """Retain the specified nine possible Q values. Only weights may change."""
    # The eighth finite difference annihilates powers below eight.
    scale = F(factorial(N), 10**N)
    radius = [w * scale / comb(N, i) for i, w in enumerate(WEIGHTS)]
    return -min(radius[::2]), min(radius[1::2])


def _norm(order, weighted):
    # Gram-Schmidt of monomials at the reference atoms, leaving the leading term monic.
    weights = [w * (t * (1 - t) if weighted else 1) for t, w in zip(SUPPORT, WEIGHTS, strict=True)]

    def inner(left, right):
        return sum(x * y * w for x, y, w in zip(left, right, weights, strict=True))

    basis = []
    for j in range(order + 1):
        v = [t**j for t in SUPPORT]
        for u in basis:
            scale = inner(v, u) / inner(u, u)
            v = [x - scale * y for x, y in zip(v, u, strict=True)]
        require(all(inner(v, u) == 0 for u in basis) and inner(v, v) > 0, "Orthogonal polynomial")
        basis.append(v)
    return inner(basis[-1], basis[-1])


def mixing_window():
    """Allow any shared rate on [0,1] with conditional iid reports."""
    return -_norm(4, False), _norm(3, True)


def finite_window(m):
    return extremum(m, False).shift, extremum(m, True).shift


def inside(bounds, window):
    return window[0] < bounds[0] and bounds[1] < window[1]


def main():
    mode, face = mode_window(), face_window()
    print("Displacement of the eighth success moment from", MOMENTS[N])
    print("Common unique modes for every seven-report input, open", *mode)
    print("Nonnegative elementary face determinants, closed", *face)
    print("m    sharp lower    sharp upper    strict faces    same unique modes")
    for m in (8, 14, 15, 50, 51):
        limits = finite_window(m)
        print(m, *limits, inside(limits, face), inside(limits, mode))
    print("Arbitrary common rate", *mixing_window())
    print("Original nine rates", *support_window())
    print("Refitted leave-one-out tail. Unequal limits of the shift denote open intervals.")
    for a, b, layers, x, y in adaptive_segments():
        print(a, b, layers, x, y)


if __name__ == "__main__":
    main()
