"""Two planned stations with hidden visits and a shared rival thickness scale.

Only the standard library is needed. Each unvisited station and each visited
station without a detection leaves the same blank on the known frame. The
readings are independent unit normals in log units with threshold zero.
"""

from dataclasses import dataclass
from heapq import heappop, heappush
from math import erfc, exp, fsum, hypot, isfinite, log, log1p, pi, sqrt
from typing import NamedTuple


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Station:
    x: float
    above: float
    below: float
    density: float


def station(x):
    # Require both tails and the probabilities of two blanks to be usable.
    require(abs(x) <= 25, "Check tail arithmetic before extending this example")
    return Station(x, 0.5 * erfc(-x / sqrt(2)), 0.5 * erfc(x / sqrt(2)), exp(-x * x / 2) / sqrt(2 * pi))


def masks(sites, both, rate=0.5):
    """Mass of report sets {}, {1}, {2}, {1,2}. Visits share a marginal rate."""
    only = rate - both
    # The all-skipped event can be much rarer than either single visit.
    neither = fsum((1.0, -rate, -rate, both))
    require(0 <= both <= rate <= 1 and neither >= 0, "Impossible joint visit probabilities")
    x, y = sites
    return (
        fsum((neither, only * x.below, only * y.below, both * x.below * y.below)),
        x.above * (only + both * y.below),
        y.above * (only + both * x.below),
        both * x.above * y.above,
    )


def atom(p, q):
    """Deviance for one atom. Sum over all mutually exclusive patterns."""
    if p == 0:
        return q
    require(q > 0, "Lost a possible report")
    if abs(p - q) < 0.1 * q:
        return p * log1p((p - q) / q) - (p - q)
    return fsum((p * (log(p) - log(q)), q, -p))


def divergence(p, q):
    return fsum(atom(a, b) for a, b in zip(p, q, strict=True))


def depth(x, y):
    """Expected conditional depth contribution per visited site."""
    d = x.x - y.x
    return fsum((x.density * d, x.above * (d * d / 2 + log(y.above) - log(x.above))))


def common_rate(actual, rival):
    """Optimal shared probability of independent visits at the rival means."""
    a, b = (x.above / 2 for x in actual)
    r, s = (x.above for x in rival)
    # Smaller root of the derivative numerator. The rearranged
    # discriminant and rationalized formula avoid cancellation.
    one = r * (1 + b)
    two = s * (1 + a)
    root = hypot(one - two, 2 * sqrt(r * s * (1 - a) * (1 - b)))
    return min(1.0, 2 * (a + b) / (one + two + root))


def indicators(actual, rival, rates):
    return fsum(
        divergence((x.above / 2, (1 + x.below) / 2), (w * y.above, (1 - w) + w * y.below))
        for x, y, w in zip(actual, rival, rates, strict=True)
    )


RULES = ("known", "conditional", "visible", "one_rate", "two_rates", "route_rate")


class Score(NamedTuple):
    status: float
    conditional: float
    rates: tuple = ()

    @property
    def total(self):
        return self.status + self.conditional


class Trial:
    """Compare one pair of truth and baseline rival means, in station order."""

    def __init__(self, m, n):
        self.actual = tuple(map(station, m))
        self.rival = tuple(map(station, n))
        require(len(self.actual) == len(self.rival) == 2, "Two sites required")
        self.matches = tuple(a.x - b.x for a, b in zip(self.actual, self.rival, strict=True))

    def shifted(self, h):
        return tuple(station(s.x + h) for s in self.rival)

    def score(self, h, t=0.25, rule="known"):
        require(0 <= t <= 0.5 and rule in RULES, "Check the survey mechanism")
        p = self.actual
        q = self.shifted(h)
        marks = fsum(depth(a, b) / 2 for a, b in zip(p, q, strict=True))
        if rule == "conditional":
            # Expected loss with one pre-list shift, before observing the sites.
            return Score(0.0, marks)
        if rule == "visible":
            # The schedule itself agrees, even for disjoint visits.
            status = fsum(
                divergence((a.above, a.below), (b.above, b.below)) / 2 for a, b in zip(p, q, strict=True)
            )
            return Score(status, marks)
        if rule == "known":
            return Score(divergence(masks(p, t), masks(q, t)), marks)
        if rule == "route_rate":
            require(t == 0.5, "Need all-or-none visits")

            def any_detection(x):
                return x[0].above + x[0].below * x[1].above

            w = min(1.0, 0.5 * any_detection(p) / any_detection(q))
            return Score(divergence(masks(p, t), masks(q, w, w)), marks, (w,))
        require(t == 0.25, "Need independent visits")
        if rule == "one_rate":
            w = common_rate(p, q)
            return Score(indicators(p, q, (w, w)), marks, (w,))
        rates = tuple(min(1.0, (a.above / 2) / b.above) for a, b in zip(p, q, strict=True))
        return Score(indicators(p, q, rates), marks, rates)

    def gradient(self, h, t=0.25, rule="known"):
        """Derivative at a fixed shift, including fitted nuisance probabilities.

        Integrate ordinary log density ratios first. The remaining terms
        differentiate the visit probabilities attached to missing readings.
        For free rates use the envelope theorem at the minimizing rates.
        """
        require(0 <= t <= 0.5 and (rule != "two_depths" or t > 0), "Check the joint visit probability")
        p = self.actual
        q = self.shifted(h)
        if rule in ("conditional", "two_depths"):
            terms = (y.x - x.x + y.density / y.above - x.density / x.above for x, y in zip(p, q, strict=True))
            return fsum(
                v * (1 if rule == "two_depths" else x.above / 2) for x, v in zip(p, terms, strict=True)
            )
        raw = fsum((x.above * (y.x - x.x) - x.density) / 2 for x, y in zip(p, q, strict=True))
        if rule == "visible":
            return raw + fsum(x.below * (y.density / y.below) / 2 for x, y in zip(p, q, strict=True))
        if rule != "known":
            fitted = self.score(h, t, rule).rates
            if rule != "route_rate":
                rates = fitted * 2 if len(fitted) == 1 else fitted
                return raw + fsum(
                    (1 + x.below) / 2 * w * (y.density / ((1 - w) + w * y.below))
                    for w, x, y in zip(rates, p, q, strict=True)
                )
            rate = joint = fitted[0]
        else:
            rate, joint = 0.5, t
        actual = masks(p, t)
        empty = masks(q, joint, rate)[0]
        alone = rate - joint
        # At site i the negative log of a blank contribution is
        # differentiated separately for an empty list and a lone report at j.
        add = []
        for i, j in ((0, 1), (1, 0)):
            y = q[i]
            add.append(actual[0] * (alone + joint * q[j].below) * (y.density / empty))
            add.append(actual[1 + j] * joint * (y.density / (alone + joint * y.below)))
        return raw + fsum(add)

    def two_depths(self, h):
        """Conditional KL given two detections, one term per measured site."""
        return Score(
            0.0, fsum(depth(a, b) / a.above for a, b in zip(self.actual, self.shifted(h), strict=True))
        )

    def post_list(self, t, conditional_minimum):
        """Expected optimum if a different shift can fit each detection list.

        Only the two-detection case contributes. Supply min_h two_depths(h).
        The two optimal shifts differ iff the true means differ and the
        two stations require different shifts for an exact match.
        """
        require(0 <= t <= 0.5, "Check the joint visit probability")
        a, b = self.actual
        return t * a.above * b.above * conditional_minimum


class Fit(NamedTuple):
    h: float
    score: Score
    gap: float
    left: float
    right: float
    evaluations: int


def profile(trial, t=0.25, rule="known", *, tol=1e-10):
    """Bracket via the conditional experiment. Control the *value* globally.

    When conditioning on two detections, the score has no dependence on
    their probability. The fixed shift for the study still enters both sites.
    """
    require(0 < tol < 1, "Positive gap required")
    require(0 <= t <= 0.5, "Check the joint visit probability")
    require(rule != "two_depths" or t > 0, "Two reports are impossible under disjoint visits")
    a, b = sorted(trial.matches)
    evaluate = trial.two_depths if rule == "two_depths" else lambda h: trial.score(h, t, rule)
    cache = {}

    def at(h):
        if h not in cache:
            require(len(cache) < 100000, "Unresolved subdivision")
            z = evaluate(h)
            require(isfinite(z.total) and min(z.status, z.conditional) > -1.0e-11, "Numerical discrepancy")
            cache[h] = z
        return cache[h]

    if a == b:
        return Fit(a, at(a), 0.0, a, b, 1)
    initial = min(at(h).total for h in (a, b, (a + b) / 2))

    def lower(h):
        # Project the joint report *status* onto one station, in addition
        # to keeping the full conditional-depth contribution. The known
        # marginal is 1/2. Under free rates a single-site rival may use
        # any retained probability between zero and its detection chance.
        def marginal(x, y):
            if rule == "visible":
                return divergence((x.above, x.below), (y.above, y.below)) / 2
            p = (x.above / 2, (1 + x.below) / 2)
            if rule == "known":
                return divergence(p, (y.above / 2, (1 + y.below) / 2))
            if p[0] <= y.above:
                return 0.0
            return divergence(p, (y.above, y.below))

        sites = zip(trial.actual, trial.shifted(h), strict=True)
        return at(h).conditional + max(marginal(x, y) for x, y in sites)

    # Outside the matching shifts, the conditional part is strictly
    # monotone away from the interval. Each marginal bound is nondecreasing.
    if rule not in ("conditional", "two_depths"):
        for _ in range(64):
            if lower(a) >= initial:
                break
            a -= 1.0
        for _ in range(64):
            if lower(b) >= initial:
                break
            b += 1.0
        require(lower(a) >= initial and lower(b) >= initial, "Check tail bounds")

    # Bisection gives one candidate. Several local extrema are possible.
    def root(lo, hi):
        for _ in range(62):
            mid = lo + (hi - lo) / 2
            if mid in (lo, hi):
                break
            if trial.gradient(mid, t, rule) < 0:
                lo = mid
            else:
                hi = mid
        return min((lo, hi), key=lambda h: abs(trial.gradient(h, t, rule)))

    candidate = root(a, b)
    at(candidate)
    heap = []

    def add(l, r):
        lower = min(at(l).total, at(r).total) - (r - l) ** 2 / 4
        heappush(heap, (max(0.0, lower), l, r))

    add(a, b)
    winner = min((candidate, *cache), key=lambda h: at(h).total)
    while at(winner).total - heap[0][0] > tol:
        _, l, r = heappop(heap)
        mid = (l + r) / 2
        require(l < mid < r, "Unresolved roundoff")
        if at(mid).total < at(winner).total - tol / 16:
            bracket = (a, mid) if trial.gradient(mid, t, rule) > 0 else (mid, b)
            winner = min((root(*bracket), mid), key=lambda h: at(h).total)
        add(l, mid)
        add(mid, r)
    return Fit(winner, at(winner), max(0.0, at(winner).total - heap[0][0]), a, b, len(cache))


VISITS = (0.0, 0.125, 0.25, 0.375, 0.5)
REGIMES = tuple((t, "known") for t in VISITS) + (
    (0.25, "one_rate"),
    (0.25, "two_rates"),
    (0.5, "route_rate"),
    (0.25, "visible"),
    (0.25, "conditional"),
    (0.25, "two_depths"),
)
LAYOUTS = {
    "A": ((0.5, -0.5), (2.5, -2.5)),
    "B": ((0.5, -0.5), (-1.5, 1.5)),
}


def schedule_slope(trial, h, t):
    """Partial derivative at fixed shift for 0<t<=1/2, known rates."""
    require(0 < t <= 0.5, "Use a positive joint visit probability")
    left = trial.actual
    right = trial.shifted(h)
    u = left[0].above * left[1].above
    v = right[0].above * right[1].above
    return fsum(
        s * (u * (log(p) - log(q)) - v * (p / q))
        for s, p, q in zip((1, -1, -1, 1), masks(left, t), masks(right, t), strict=True)
    )


def slope_range(trial, l, r, t):
    """Enclose the slope at one t as h ranges from l to r, ignoring roundoff."""
    low = trial.shifted(l)
    high = trial.shifted(r)
    x, y = trial.actual
    u = x.above * y.above
    v = low[0].above * low[1].above
    w = high[0].above * high[1].above
    start = masks(low, t)
    end = masks(high, t)
    # The singleton probabilities involve a factor increasing with h
    # and another decreasing with h. Take opposite endpoints.
    lower = (end[0], masks((low[0], high[1]), t)[1], masks((high[0], low[1]), t)[2], start[3])
    upper = (start[0], masks((high[0], low[1]), t)[1], masks((low[0], high[1]), t)[2], end[3])
    terms = []
    for sign, p, a, b in zip((1, -1, -1, 1), masks(trial.actual, t), lower, upper, strict=True):
        small = u * (log(p) - log(b)) - w * p / a
        large = u * (log(p) - log(a)) - v * p / b
        terms.append((small, large) if sign == 1 else (-large, -small))
    return tuple(fsum(column) for column in zip(*terms, strict=True))


def shift_intervals(trial, l, r, threshold, side=""):
    """Reject any possible minimizer competing with the threshold.

    At the crossing require instead that any remaining candidate has
    slope below 2 for A and above 3 for B, across the *whole* t interval.
    """
    from functools import lru_cache

    mid = (l + r) / 2

    @lru_cache(None)
    def bound(h):
        return trial.score(h, mid).total - abs(schedule_slope(trial, h, mid)) * (r - l) / 2

    # Beyond these bounds even the conditional term is too high.
    span = 13.0
    require(all(-span < x < span for x in trial.matches), "Check matching shifts")
    require(
        all(trial.score(h, rule="conditional").total > threshold for h in (-span, span)),
        "Insufficient tail bound",
    )
    stack = [(-span, span)]
    leaves = []
    while stack:
        a, b = stack.pop()
        lower = min(bound(a), bound(b)) - (b - a) ** 2 / 4
        if lower > threshold:
            leaves.append((a, b, "value", lower))
            continue
        if side and b - a < 0.5:
            if side == "A":
                z = slope_range(trial, a, b, r)[1]
                if z < 2.0:
                    leaves.append((a, b, "upper", z))
                    continue
            if side == "B":
                z = slope_range(trial, a, b, l)[0]
                if z > 3.0:
                    leaves.append((a, b, "lower", z))
                    continue
        if b - a < 1e-6:
            return []
        c = (a + b) / 2
        stack.extend(((c, b), (a, c)))
    return leaves


def cover():
    a, b = (Trial(*means) for means in LAYOUTS.values())

    def upper(trial, l, r):
        h = profile(trial, (l + r) / 2).h
        return h, max(trial.score(h, x).total for x in (l, r)) + 1.0e-7

    def region(label, l, r, larger, smaller):
        h, target = upper(smaller, l, r)
        leaves = shift_intervals(larger, l, r, target)
        if leaves:
            yield label, l, r, h, target, leaves
        else:
            require(r - l > 1.0e-8, "Unresolved crossing")
            m = (l + r) / 2
            yield from region(label, l, m, larger, smaller)
            yield from region(label, m, r, larger, smaller)

    l, r = 0.46, 0.461
    yield from region("A>B", 0.0, l, a, b)
    yield from region("B>A", r, 0.5, b, a)
    for name, trial in (("A", a), ("B", b)):
        h, target = upper(trial, l, r)
        leaves = shift_intervals(trial, l, r, target, name)
        require(leaves and any(p[2] != "value" for p in leaves), "Unresolved slope control")
        yield name, l, r, h, target, leaves


def ledger():
    """One row per design and comparison, including the extra crossing checks."""
    for name, (truth, rival) in LAYOUTS.items():
        trial = Trial(truth, rival)
        for t, mode in REGIMES + ((0.460068, "known"), (0.460069, "known")):
            answer = profile(trial, t, mode)
            p = trial.two_depths(0.0) if mode == "two_depths" else trial.score(0.0, t, mode)
            score = answer.score
            w = score.rates
            yield dict(
                layout=name,
                rule=mode,
                t=t if mode not in ("visible", "conditional", "two_depths") else "",
                fixed=p.total,
                h=answer.h,
                minimum=score.total,
                status=score.status,
                depth=score.conditional,
                rate1=w[0] if w else "",
                rate2=w[-1] if w else "",
                lower_h=answer.left,
                upper_h=answer.right,
                gap=answer.gap,
                gradient=trial.gradient(answer.h, t, mode),
            )


def main():
    import argparse
    import csv
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", action="store_true", help="Print details and convergence checks for every regime"
    )
    args = parser.parse_args()
    rows = list(ledger())
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return
    minima = {(r["layout"], r["rule"], r["t"]): r["minimum"] for r in rows}
    print("Minimum expected separation in nats")
    print(f"{'experiment':<16} {'t':>8} {'A':>12} {'B':>12} {'A minus B':>12}")
    for row in rows:
        if row["layout"] != "A":
            continue
        t, rule = row["t"], row["rule"]
        a, b = (minima[item, rule, t] for item in LAYOUTS)
        print(f"{rule:<16} {t!s:>8} {a:12.8f} {b:12.8f} {a - b:+12.8f}")
    print("Allow a separate conditional fit for each realized list (expected nats)")
    for name, (m, n) in LAYOUTS.items():
        v = Trial(m, n)
        best = minima[name, "two_depths", ""]
        print(name, "for t = 0, 0.25, 0.5", *(f"{v.post_list(t, best):.8f}" for t in (0.0, 0.25, 0.5)))
    x = Trial((-9.0, 0.0), (9.0, 0.0))
    win = profile(x, 0.375)
    print(f"Separate shifts {x.matches}. Joint example h = {win.h:.5f}, loss = {win.score.total:.8f} nats.")
    print("Numerical gaps are bounds on values before roundoff. For the crossing run paired_certificate.py.")


if __name__ == "__main__":
    main()
