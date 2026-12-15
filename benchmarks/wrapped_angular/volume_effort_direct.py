"""Independent checks of the expected scores on the two signed synthetic fields.

Integrate the observed density directly on each interval where a detection
is possible. Recover the nuisance optimum numerically by clipping a common
multiple. Search for minima on a mesh and refine without using derivatives.
"""

import argparse
from decimal import Decimal, localcontext
import csv
from functools import lru_cache
from itertools import product
from math import log
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, roots_legendre, xlogy

from .volume_detection import HERE as PARENT, fields

HERE = PARENT.parent / "effort"
NOISE = 0.4
RANGES = {"inner": np.arange(72), "outer": np.arange(72, 96), "all": np.arange(96)}
# Rates of recording each type given the side of the cutoff. Factor out
# visits analytically, unlike the v,a,b table in the primary calculation.
RECORDING = {
    "complete": (1, 1),
    "omitted": (1, 0),
    "partial": (1, 0.5),
    "visits": (0.5, 0.5),
    "limits": (0.5, 1),
    "some": (0.5, 0.25),
    "missed": (0.5, 0),
    "sparse": (0.5, 0),
    "marks": (1, 0),
    "halfmarks": (0.5, 0),
    "flexible0": (0.5, 0),
    "flexible": (0.5, 0.5),
    "outer": (1, 0),
    "labeled": (1, 0),
    "hidden": (1, 0),
}


def require(condition, why):
    if not condition:
        raise ValueError(why)


def clipped(actual, rival):
    """Information projection via a mass-conserving multiplier, station by station.

    All flexible experiments have at least half the true mass on blanks.
    """
    left = np.ones_like(actual[2])
    right = 1 / actual[2]
    require(np.all((right >= 1) & (right < 2.1)), "Check projection range")
    capacity = np.array([*rival, np.ones_like(right)])
    for _ in range(51):
        mid = (left + right) * 0.5
        mass = np.minimum(capacity, actual * mid).sum(axis=0)
        left = np.where(mass < 1, mid, left)
        right = np.where(mass >= 1, mid, right)
    answer = np.minimum(capacity, actual * right)
    require(np.max(abs(answer.sum(axis=0) - 1)) < 2e-14, "Mass mismatch")
    return answer


@lru_cache(maxsize=4)
def rule(order):
    return roots_legendre(order)


def intervals(mean, cutoffs, order):
    nodes, weights = rule(order)
    # Integrate against the true normal density. Split the acceptance function
    # at every possible threshold, before truncating the numerical integral.
    limits = [(log(c) - mean) / NOISE for c in cutoffs] + [np.full_like(mean, 32.0)]
    require(np.all(limits[0] > -32) and np.all(limits[-2] < 32), "Recheck quadrature truncation")
    for i, (a, b) in enumerate(zip(limits, limits[1:]), 1):
        half = (b - a)[:, None] / 2
        z = half * (nodes + 1) + a[:, None]
        prob = np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
        yield mean[:, None] + NOISE * z, prob * weights * half * i / len(cutoffs)


def branches(means, cuts):
    levels = (np.log(cuts)[:, None] - means) / NOISE
    return ndtr(-levels).mean(axis=0), ndtr(levels).mean(axis=0)


def logratio(yes, assumed):
    return xlogy(yes, yes) - xlogy(yes, assumed)


class Observation:
    """One known threshold or a lost threshold label at each site."""

    def __init__(self, means, other, index, scenario, cutoffs, order):
        self.t = means
        self.n = other
        self.cuts = cutoffs
        self.scenario = scenario
        self.a, self.b = RECORDING[scenario]
        if scenario == "outer":
            self.a = np.where(index < 72, 1.0, 0.5)
        self.p, self.q = branches(means, cutoffs)
        self.actual = self.categories(self.p, self.q)
        self.nodes = list(intervals(means, cutoffs, order))
        self.mass = sum(w.sum(axis=1) for _, w in self.nodes)
        self.center = sum(((y - means[:, None]) * w).sum(axis=1) for y, w in self.nodes)
        require(abs(self.mass - self.p).max() < 1.0e-11, "Detected mass did not integrate")

    def categories(self, p, q):
        return np.array([self.a * p, self.b * q, (1 - self.a) * p + (1 - self.b) * q])

    def score(self, h, full=False):
        n = self.n + h * NOISE
        r, s = branches(n, self.cuts)
        candidate = self.categories(r, s)
        if self.scenario in ("flexible", "flexible0"):
            candidate = clipped(self.actual, (r, s))
        # Each exact value contributes the log ratio of the two displayed
        # densities. The conditioning or optimization changes their integrals.
        constant = np.log(r) - np.log(self.p)
        if full:
            integral = 0.0
            for y, w in self.nodes:
                truth = -0.5 * ((y - self.t[:, None]) / NOISE) ** 2
                rival = -0.5 * ((y - n[:, None]) / NOISE) ** 2
                integral = integral + ((truth - rival + constant[:, None]) * w).sum(axis=1)
        else:
            # Only for repeated search. Use the same numerical first moment.
            gap = self.t - n
            integral = self.mass * (constant + 0.5 * (gap / NOISE) ** 2) + self.center * gap / NOISE**2
        status = logratio(self.actual, candidate).sum(axis=0)
        if self.scenario in ("marks", "halfmarks"):
            status = np.zeros_like(self.t)
        return np.stack([status, self.a * integral])


def experiment(means, other, index, scenario, order):
    parts = {"labeled": [(0.1,), (0.4,)], "hidden": [(0.1, 0.4)]}.get(scenario, [(0.2,)])
    observations = [Observation(means, other, index, scenario, cuts, order) for cuts in parts]

    def score(h, full=False):
        return sum(o.score(h, full) for o in observations) / len(parts)

    return score


def mesh(loss, low, high):
    points = np.linspace(low, high, 33)
    vals = np.array([loss(x) for x in points])
    best = min(vals)
    # Include the two end cells, even if the interior values are monotone.
    candidates = [(0, 1), (-2, -1)]
    for j in range(1, len(points) - 1):
        if vals[j] <= min(vals[j - 1], vals[j + 1]):
            candidates.append((j - 1, j + 1))
    for i, j in candidates:
        a = minimize_scalar(loss, bounds=(points[i], points[j]), method="bounded", options={"xatol": 1.0e-13})
        require(a.success, "Refinement failed")
        best = min(best, a.fun)
    return best


SQRT_TAU = Decimal("2.50662827463100050241576528481104525300698674060993831662992357634229365458")


def small_tail(x, depth):
    """For nonnegative Decimal x compute Q(x) without binary64 tail calls."""
    if x >= 6:
        # Laplace continued fraction for Q(x)/phi(x).
        r = x
        for j in range(depth, 0, -1):
            r = x + j / r
        return (-x * x / 2).exp() / SQRT_TAU / r
    # Integral of the alternating power series of the unnormalized density.
    term = total = x
    for k in range(1, 260):
        term *= -x * x / (2 * k)
        add = term / (2 * k + 1)
        total += add
        if abs(add) < Decimal("1e-64"):
            return Decimal(".5") - total / SQRT_TAU
    raise ArithmeticError("Small tail series did not converge")


def caps(data, path, depth=144):
    """Independent post-analysis check at the saved shifts, including small positive costs."""
    biggest = 0.0
    seen = set()
    with localcontext() as ctx, (path / "caps.csv").open(encoding="ascii", newline="") as stream:
        ctx.prec = 170
        cutoff = Decimal(".2").ln()
        scatter = Decimal(".4")

        @lru_cache(maxsize=None)
        def upper(m, h):
            z = (Decimal(m) - cutoff) / scatter + h
            q = small_tail(abs(z), depth)
            return 1 - q if z >= 0 else q

        for record in csv.DictReader(stream):
            s, t = int(record["layout"]), int(record["truth"])
            key, scenario, phase = record["mask"], record["experiment"], record["shift"]
            keyset = s, t, key, scenario, phase
            require(keyset not in seen, "Duplicate projection")
            seen.add(keyset)
            h = Decimal(record["h"])
            costs = [[], []]
            for i in RANGES[key]:
                s1 = upper(data[s, t][i], Decimal(0))
                r = upper(data[s, 1 - t][i], h)
                for k, (p, q) in enumerate(
                    ((s1 / 2, r), ((1 - s1) / 2 if scenario == "flexible" else 0, 1 - r))
                ):
                    if p > q:
                        costs[k].append(p * (p / q).ln() + (1 - p) * ((1 - p) / (1 - q)).ln())
            for k, name in enumerate(("detection", "limit")):
                expected = sum(costs[k], Decimal(0))
                require(len(costs[k]) == int(record[name + "s"]), "Active constraints")
                saved = Decimal(record[name + "_cost"])
                if not expected:
                    require(not saved, "Nonzero cost for inactive constraint")
                else:
                    require(expected > 0 and saved > 0, "Lost a positive cost")
                    biggest = max(biggest, float(abs(saved / expected - 1)))
    expected_keys = {
        (s, t, k, c, p)
        for (s, t), k, c, p in product(data, RANGES, ("flexible", "flexible0"), ("fixed", "profiled"))
    }
    require(seen == expected_keys, "Projection roster")
    require(biggest < 1e-8, "Relative projection error")
    return biggest


def rare_bounds(data, path, depth=144, precision=170, radius="1e-14"):
    """Numerical bracket for the difference of two nearly equal minima.

    Both profiles are strictly convex here. The additional limit cost
    is nondecreasing. Check the signs of both derivatives near the
    reported shift and compare the cost at the two endpoints.
    """
    with localcontext() as ctx, (path / "caps.csv").open(encoding="ascii", newline="") as stream:
        ctx.prec = precision
        cutoff = Decimal(".2").ln()
        noise = Decimal(".4")
        radius = Decimal(radius)
        require(radius > 0, "Positive bracket radius required")
        result = {}

        def distribution(x):
            # x is the standardized mean above the threshold.
            tail = small_tail(abs(x), depth)
            density = (-x * x / 2).exp() / SQRT_TAU
            return (1 - tail, tail, density) if x >= 0 else (tail, 1 - tail, density)

        def evaluate(pairs, h):
            gradient = increase = extra = Decimal(0)
            for m, n in pairs:
                x = (Decimal(m) - cutoff) / noise
                y = (Decimal(n) - cutoff) / noise + h
                s, p, f = distribution(x)
                r, q, g = distribution(y)
                a, b = s / 2, p / 2
                gradient += (s * (y - x + g / r) - f) / 2
                if a > r:
                    gradient += g * (r - a) / (q * r)
                if b > q:
                    increase += g * (b - q) / (q * r)
                    extra += b * (b / q).ln() + (1 - b) * ((1 - b) / r).ln()
            return gradient, gradient + increase, extra

        for row in csv.DictReader(stream):
            if (row["truth"], row["mask"], row["experiment"], row["shift"]) != (
                "1",
                "all",
                "flexible",
                "profiled",
            ):
                continue
            layout = int(row["layout"])
            require(layout not in result, "Repeated solution")
            h = Decimal(row["h"])
            pairs = tuple(zip(data[layout, 1], data[layout, 0], strict=True))
            a, b, low = evaluate(pairs, h - radius)
            c, d, high = evaluate(pairs, h + radius)
            require(max(a, b) < 0 < min(c, d), "Flexible solutions not bracketed")
            require(0 < low < high and high / low - 1 < Decimal("1e-9"), "Check limit cost range")
            saved = Decimal(row["limit_cost"])
            require(abs(saved / low - 1) < Decimal("1e-8"), "Check archived limit cost")
            result[layout] = low, high
        require(set(result) == {s for s, _ in data}, "Missing flexible solution")
        return result


def replay(order=160, path=HERE):
    from .volume_effort import station, survey

    # The primary functions above enter only the discrepancy calculation.
    data = fields()
    with (path / "surveys.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    names = {(s, t, k, c) for (s, t), k, c in product(data, RANGES, RECORDING)}
    delta = total = optimum = 0.0
    count = 0
    for datum in rows:
        s, t = int(datum["layout"]), int(datum["truth"])
        mask, scenario = datum["mask"], datum["experiment"]
        names.remove((s, t, mask, scenario))
        ix = RANGES[mask]
        m, n = data[s, t], data[s, 1 - t]
        truth, other = np.array(m)[ix], np.array(n)[ix]
        alternate = experiment(truth, other, ix, scenario, order)
        shifts = (truth - other) / NOISE
        best = mesh(lambda h: alternate(h).sum(), shifts.min(), shifts.max())
        optimum = max(optimum, abs(best - float(datum["minimum"])))
        checks = tuple(survey(m, n, mask, scenario))
        for h, tag in ((0.0, "fixed_"), (float(datum["h"]), "")):
            direct = alternate(h, True)
            primary = np.array([station(x, h)[:2] for x in checks]).reshape(len(ix), -1, 2).sum(axis=1)
            archived = np.array([float(datum[tag + k]) for k in ("status", "depth")])
            delta = max(delta, abs(direct.T - primary).max())
            total = max(
                total,
                abs(direct.sum(axis=1) - archived).max(),
                abs(direct.sum() - float(datum["fixed" if tag else "minimum"])),
            )
            count += len(ix)
    require(not names and count == 34560, "Incomplete design")
    require(delta < 1.0e-9 and total < 1.0e-9 and optimum < 1.0e-8, "Numerical disagreement")
    return count, len(rows), float(delta), float(total), float(optimum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=160)
    args = parser.parse_args()
    n, k, station, group, minimum = replay(args.order)
    error = caps(fields(), HERE)
    print(f"Maximum relative discrepancy in 72 projection rows {error:.3g}")
    for layout, (low, high) in rare_bounds(fields(), HERE).items():
        print(f"Numerical limit cost near both minima · {layout} · {low:.14e} to {high:.14e} nats")
    print(f"Checked {n} site comparisons, {k} optimizations")
    print(
        f"Maximum absolute change in nats · station {station:.3g} · sum {group:.3g} · minimum {minimum:.3g}"
    )


if __name__ == "__main__":
    main()
