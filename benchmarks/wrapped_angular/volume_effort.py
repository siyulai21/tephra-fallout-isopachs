"""Information about two synthetic deposits when visits or results go unrecorded.

The frame experiment sees an exact reading, an upper limit or a blank at
each planned site. In the conditional experiment the detection locations
are given. See effort/PLAN.md for inputs, contrasts and numerical targets.
"""

import argparse
import csv
from heapq import heappop, heappush
from itertools import combinations, product
from math import erfc, fsum, isfinite, log, sqrt
from pathlib import Path
import sys
from typing import NamedTuple

if __package__:
    from . import volume_detection as v
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import volume_detection as v

HERE = v.HERE.parent / "effort"
PLAN = "f9cd4c1fff66c9c3536a2d1551d09ae6b57ae126fd742c7a725f62d941260e82"
ACCURACY = 5e-11
MARGIN = 1e-7
# Probability of visit, detection retention, limit retention.
SCENARIOS = {
    "complete": (1, 1, 1),
    "partial": (1, 1, 0.5),
    "omitted": (1, 1, 0),
    "visits": (0.5, 1, 1),
    "some": (0.5, 1, 0.5),
    "sparse": (0.5, 1, 0),
    "missed": (1, 0.5, 0),
    "limits": (1, 0.5, 1),
    "outer": (1, 1, 0),  # see survey() for last two rings
    "marks": (1, 1, 0),
    "halfmarks": (0.5, 1, 0),
    "flexible": (0.5, 1, 1),
    "flexible0": (0.5, 1, 0),
    "labeled": (1, 1, 0),
    "hidden": (1, 1, 0),
}


class Tails(NamedTuple):
    high: float
    low: float
    density: float


def tails(z):
    # Independent equal-probability cutoffs at each station.
    # Both tails matter even when one rounds to one.
    k = len(z)
    a = fsum(erfc(x / sqrt(2)) for x in z) / (2 * k)
    b = fsum(erfc(-x / sqrt(2)) for x in z) / (2 * k)
    v.check(min(a, b) >= 1.0e-316, "Tail outside supported numerical range")
    return Tails(a, b, fsum(v.density(x) for x in z) / k)


class Site(NamedTuple):
    z: tuple
    gap: float
    saved: float
    limits: float
    law: str
    truth: Tails
    weight: float


def position(z, gap, saved, limits, law="frame", weight=1.0):
    """Cutoffs in true noise SD from the mean, true minus rival shift in SD."""
    z = tuple(z)
    v.check(z and all(map(isfinite, (*z, gap, weight))), "Finite cutoffs and shift required")
    v.check(0 <= saved <= 1 and 0 <= limits <= 1 and 0 < weight <= 1, "Invalid probability")
    v.check(law in ("frame", "marks", "flexible"), "Unknown experiment")
    if law != "frame":
        v.check(len(z) == 1, "Conditioning and profiling here require one threshold")
    return Site(z, gap, saved, limits, law, tails(z), weight)


def survey(truth, alternative, mask, experiment):
    """A labeled threshold gives two equally weighted known-threshold terms."""
    v.check(len(truth) == len(alternative) == 96, "Expected eight rings")
    visit, a, b = SCENARIOS[experiment]
    cuts = (log(0.1), log(0.4)) if experiment in ("labeled", "hidden") else (v.CUTOFF,)
    blocks = [(t,) for t in cuts] if experiment == "labeled" else [cuts]
    law = (
        "marks"
        if experiment.endswith("marks")
        else "flexible"
        if experiment.startswith("flexible")
        else "frame"
    )
    for j in range(96)[v.DESIGNS[mask]]:
        chance = 0.5 if experiment == "outer" and j >= 72 else visit
        gap = (truth[j] - alternative[j]) / v.SCATTER
        for group in blocks:
            yield position(
                ((c - truth[j]) / v.SCATTER for c in group), gap, chance * a, chance * b, law, 1 / len(blocks)
            )


def project(high, low, r, q):
    """KL projection of three probabilities on the two rival reporting caps.

    Return the rival detection, limit and blank masses. r+q=1, each positive.
    """
    rest = max(0.0, fsum((1.0, -high, -low)))
    if high > r:
        # At the vertex, any allocation of the other mass is optimal.
        mass = low + rest
        if not mass:
            return r, 0.0, q
        return r, q * (low / mass), q * (rest / mass)
    if low > q:
        mass = high + rest
        if not mass:
            return 0.0, q, r
        return r * (high / mass), q, r * (rest / mass)
    return high, low, rest


def deviance(p, q):
    """p log(p/q) + q - p for positive p,q. Preserve very small tail costs."""
    u = (p - q) / q
    if abs(u) < 0.01:
        # (1+u) log(1+u)-u = u^2/2-u^3/6+u^4/12-...
        return q * u * u * fsum((-u) ** k / ((k + 1) * (k + 2)) for k in range(9))
    return fsum((p * (log(p) - log(q)), q, -p))


def bernoulli(p, other, r, q):
    # Supply both probabilities directly. If the larger probabilities
    # round to one, the rare-event deviance still carries the first-order cost.
    return deviance(p, r) + deviance(other, q)


def excess(probability, other, rate, cap, opposite):
    """Positive iff the saved category exceeds its rival cap.

    Form the difference using the smaller tail when the rival probability
    exceeds one half. A saved probability rounded to one may still bind.
    """
    if cap > 0.5:
        return opposite - (other + (1 - rate) * probability)
    return rate * probability - cap


def categorical(x, rival):
    """Return status loss and derivative w.r.t. the standardized rival shift."""
    s, p, _ = x.truth
    r, q, g = rival
    a, b = x.saved, x.limits
    if x.law == "marks":
        return 0.0, 0.0
    if x.law == "flexible":
        if excess(s, p, a, r, q) > 0:
            other = (1 - a) * s + p
            return bernoulli(a * s, other, r, q), other * (g / q) - a * s * (g / r)
        if excess(p, s, b, q, r) > 0:
            other = (1 - b) * p + s
            return bernoulli(b * p, other, q, r), b * p * (g / q) - other * (g / r)
        return 0.0, 0.0
    empty = (1 - a) * s + (1 - b) * p
    other = (1 - a) * r + (1 - b) * q
    v.check(not empty or other > 0, "Blank outside supported numerical range")
    loss = fsum(
        (
            a * deviance(s, r),
            b * deviance(p, q),
            deviance(empty, other) if empty else 0.0,
        )
    )
    diff = p - q if r > 0.5 else r - s
    # Form density / tail first. A probability ratio can overflow even
    # when its product with the normal density is small.
    gradient = diff * fsum((a * (g / r), b * (g / q), (a - b) ** 2 * (g / other) if empty else 0.0))
    return loss, gradient


class Score(NamedTuple):
    status: float
    depth: float
    gradient: float

    @property
    def total(self):
        return self.depth + self.status


def station(x, h=0.0):
    d = x.gap - h
    rival = tails(tuple(z + d for z in x.z))
    status, gradient = categorical(x, rival)
    s, _, f = x.truth
    r, _, g = rival
    depth = x.saved * fsum((f * d, 0.5 * s * d * d, s * (log(r) - log(s))))
    shift = x.saved * fsum((-f, -s * d, s * (g / r)))
    return Score(x.weight * status, x.weight * depth, x.weight * (gradient + shift))


def value(sites, h=0.0):
    return Score(*(fsum(col) for col in zip(*(station(x, h) for x in sites), strict=True)))


class Fit(NamedTuple):
    shift: float
    score: Score
    gap: float


def profile(sites, tol=ACCURACY):
    """Bisection gives only a candidate. Chord bounds check the entire hull."""
    v.check(sites and 0 < tol < 1, "Nonempty experiment and positive tolerance required")
    # Rows with no observable signal cannot constrain the optimum.
    sites = [x for x in sites if x.saved or (x.law != "marks" and x.limits)]
    if not sites:
        return Fit(0.0, Score(0.0, 0.0, 0.0), 0.0)
    left = min(x.gap for x in sites)
    right = max(x.gap for x in sites)
    if left == right:
        return Fit(left, value(sites, left), 0.0)
    count = fsum(x.weight for x in sites)
    seen = {}

    def at(h):
        if h not in seen:
            v.check(len(seen) < 100000, "Global gap unresolved")
            seen[h] = value(sites, h)
        return seen[h]

    def root(a, b):
        for _ in range(64):
            m = a + (b - a) * 0.5
            if m in (a, b):
                break
            if at(m).gradient < 0:
                a = m
            else:
                b = m
        return min((a, b), key=lambda h: abs(at(h).gradient))

    heap = []

    def consider(a, b):
        # F'' <= count. Subtract count*h^2/2 and use the chord of the
        # resulting concave function. The gap is numerical, before roundoff.
        lo = min(at(a).total, at(b).total) - count * (b - a) ** 2 / 8
        heappush(heap, (max(0.0, lo), a, b))

    v.check(at(left).gradient <= 1e-10 and at(right).gradient >= -1e-10, "Derivative bracket")
    best = root(left, right)
    consider(left, right)
    while at(best).total - heap[0][0] > tol:
        _, a, b = heappop(heap)
        m = a + (b - a) * 0.5
        v.check(a < m < b, "Numerical resolution exhausted")
        if at(m).total < at(best).total - tol / 16:
            # The bracket can contain several local extrema. Even if a
            # subsequent root is poor, m remains an admissible upper bound.
            p, q = (left, m) if at(m).gradient > 0 else (m, right)
            candidate = root(p, q)
            best = min((m, candidate), key=lambda h: at(h).total)
        consider(a, m)
        consider(m, b)
    return Fit(best, at(best), max(0.0, at(best).total - heap[0][0]))


def controls():
    """Run before interpreting layout scores, also without the synthetic fields."""
    # Unit noise and a log threshold of zero. There are two local minima.
    challenge = (position((-2.5,), 0.0, 0.001, 0.5), position((0.0,), 5.0, 0.001, 0.5))
    signs = [value(challenge, h).gradient > 0 for h in (0.0, 1.0, 4.0, 5.0)]
    v.check(signs == [False, True, False, True], "Multiple-extrema control")
    fit = profile(challenge)
    v.check(4.85 < fit.shift < 4.86 and 0.0879543304 < fit.score.total < 0.0879543305, "Global minimum")
    simple = (position((0.0,), 0.625, 1.0, 1.0), position((1.0,), 0.625, 0.5, 0.0, "marks"))
    v.check(profile(simple).score.total == 0.0 and profile(simple).shift == 0.625, "Confounded shapes")
    v.check(station(position((0.3,), 1.0, 0.0, 0.0)).total == 0.0, "No retained records")
    saved = (0.12, 0.08)
    for a, b in (saved, (0.8, 0.12), (0.04, 0.9)):
        hi, lo, blank = project(a, b, 0.4, 0.6)
        v.check(0 <= hi <= 0.4 and 0 <= lo <= 0.6 and abs(hi + lo + blank - 1) < 1e-14, "Projection")
    print(f"Controls passed. Two-minimum example · shift {fit.shift:.8f} · loss {fit.score.total:.10f}")


def validate(scores):
    tol = 1.0e-9
    for name, s in scores.items():
        if min(s) < -tol:
            raise ValueError(f"Negative {name} loss")
    for k in (0, 1):

        def get(key):
            return scores[key][k]

        for a, b, factor in (
            ("complete", "partial", 1),
            ("complete", "omitted", 1),
            ("sparse", "missed", 1),
            ("complete", "visits", 2),
            ("marks", "halfmarks", 2),
        ):
            v.check(abs(get(a) - factor * get(b)) < tol, f"Expected identity {a}, {b}")
        for chain in (
            ("visits", "some", "sparse", "halfmarks"),
            ("complete", "limits", "missed"),
            ("complete", "outer", "sparse"),
            ("complete", "marks"),
            ("labeled", "hidden"),
            ("visits", "flexible", "flexible0", "halfmarks"),
            ("sparse", "flexible0"),
        ):
            v.check(all(get(a) >= get(b) - tol for a, b in zip(chain, chain[1:])), f"Expected order {chain}")


def row(labels, sites):
    fixed = value(sites)
    h, optimized, gap = profile(sites)
    for score in (fixed, optimized):
        v.check(min(score.status, score.depth) >= -1e-9 and all(map(isfinite, score)), "Invalid score")
    v.check(gap <= ACCURACY and optimized.total <= fixed.total + 1e-9, "Unresolved minimum")
    v.check(abs(optimized.gradient) < 1e-8, "Large gradient on design")
    return dict(
        **labels,
        expected=fsum(x.weight * x.saved * x.truth.high for x in sites),
        fixed=fixed.total,
        fixed_status=fixed.status,
        fixed_depth=fixed.depth,
        h=h,
        minimum=optimized.total,
        status=optimized.status,
        depth=optimized.depth,
        derivative=optimized.gradient,
        optimization_gap=gap,
    )


def design(data, layout, truth):
    parent = data[layout, truth], data[layout, 1 - truth]
    reference = [v.position(m, n) for m, n in zip(*parent, strict=True)]
    for key, indices in v.DESIGNS.items():
        ref = reference[indices]
        base = v.values(ref)
        previous = v.values(ref, v.minimize(ref, 1)[0]).reported
        scores = {}
        for choice in SCENARIOS:
            sites = tuple(survey(*parent, key, choice))
            labels = dict(layout=layout, truth=truth, mask=key, experiment=choice)
            d = row(labels, sites)
            if choice == "complete":
                v.check(
                    max(
                        abs(d["fixed"] - base.reported),
                        abs(d["fixed_status"] - base.binary),
                        abs(d["minimum"] - previous),
                    )
                    < 1.0e-9,
                    "Mismatch with complete survey",
                )
            scores[choice] = (d["fixed"], d["minimum"])
            yield d
        validate(scores)


def cap_rows(data, estimates):
    """Separate active constraints. Costs can vanish in the rounded total."""
    for r in estimates:
        name = r["experiment"]
        if name not in ("flexible", "flexible0"):
            continue
        s, t, k = r["layout"], r["truth"], r["mask"]
        sites = tuple(survey(data[s, t], data[s, 1 - t], k, name))
        for label, h in (("fixed", 0.0), ("profiled", r["h"])):
            high = []
            low = []
            for x in sites:
                u = tails((x.z[0] + (x.gap - h),))
                status = station(x, h).status
                if excess(x.truth.high, x.truth.low, x.saved, u.high, u.low) > 0:
                    high.append(status)
                elif excess(x.truth.low, x.truth.high, x.limits, u.low, u.high) > 0:
                    low.append(status)
                else:
                    v.check(status == 0.0, "Inactive cap")
            a, b = fsum(high), fsum(low)
            expected = r["fixed_status" if label == "fixed" else "status"]
            v.check(abs(a + b - expected) < 1.0e-12, "Projection decomposition")
            yield dict(
                layout=s,
                truth=t,
                mask=k,
                experiment=name,
                shift=label,
                h=h,
                detections=len(high),
                limits=len(low),
                detection_cost=a,
                limit_cost=b,
            )


def products():
    v.checked(HERE / "PLAN.md", PLAN)
    data = v.fields()
    estimates = [r for s, t in data for r in design(data, s, t)]

    def metrics():
        for r in estimates:
            yield (r["layout"], r["truth"], r["experiment"], r["mask"]), (r["fixed"], r["minimum"])

    lookup = dict(metrics())
    v.check(len(lookup) == len(estimates) == 270, "Estimate roster")
    extra = []
    for s, t, choice in product(v.SEEDS, (0, 1), SCENARIOS):
        inner, outer, both = (lookup[s, t, choice, key] for key in ("inner", "outer", "all"))
        cost = [u - a - b for u, a, b in zip(both, inner, outer, strict=True)]
        v.check(abs(cost[0]) < 1e-9 and cost[1] >= -1e-9, "Common shift penalty")
        gain = (both[0] - inner[0], both[1] - inner[1])
        lookup[s, t, choice, "gain"] = gain
        extra.append(
            dict(
                layout=s,
                truth=t,
                experiment=choice,
                extra_fixed=gain[0],
                extra_profiled=gain[1],
                shared_cost=cost[1],
            )
        )
    gaps = []
    for t, key, choice in product((1, 0), ("all", "inner", "outer", "gain"), SCENARIOS):
        for i, j in combinations(v.SEEDS, 2):
            left = lookup[i, t, choice, key]
            right = lookup[j, t, choice, key]
            gaps.append(
                dict(
                    truth=t,
                    mask=key,
                    experiment=choice,
                    left=i,
                    right=j,
                    fixed=left[0] - right[0],
                    profiled=left[1] - right[1],
                )
            )
    return dict(surveys=estimates, gains=extra, gaps=gaps, caps=list(cap_rows(data, estimates)))


def verify(name, table, path=HERE):
    target = path / (name + ".csv")
    peak = v.verify(table, target)
    if name == "caps":
        with target.open(encoding="ascii", newline="") as f:
            for row, archived in zip(table, csv.DictReader(f), strict=True):
                for key in ("detection_cost", "limit_cost"):
                    v.check(
                        abs(float(archived[key]) - row[key]) <= abs(row[key]) * 1.0e-8,
                        f"Check relative precision of {key}",
                    )
    return peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--controls", action="store_true", help="Only invented two-site and projection tests")
    group.add_argument("--out", type=Path, help="Create a new directory for all four tables")
    opt = parser.parse_args()
    controls()
    if opt.controls:
        return
    results = products()
    if opt.out is not None:
        opt.out.mkdir(parents=True, exist_ok=False)
    for name, table in results.items():
        if opt.out is not None:
            with (opt.out / (name + ".csv")).open("xb") as out:
                out.write(v.encoded(table))
        else:
            peak = verify(name, table)
            print(f"{name} · {len(table)} rows · max absolute change {peak:.3g}")
    peak = max(r["optimization_gap"] for r in results["surveys"])
    print(f"Largest subdivision bound before roundoff {peak:.4g} nats")
    for choice in ("complete", "sparse", "halfmarks"):
        values = [
            g["profiled"]
            for g in results["gaps"]
            if (g["truth"], g["mask"], g["experiment"]) == (1, "all", choice)
        ]
        print(
            choice,
            "· broad, all, profiled · pair signs",
            " ".join("+" if x > MARGIN else "-" if x < -MARGIN else "?" for x in values),
        )


if __name__ == "__main__":
    main()
