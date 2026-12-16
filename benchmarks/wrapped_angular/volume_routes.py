"""Exhaust adjacent pairings and compare larger routes on the published synthetic fields."""

import argparse
import csv
from io import StringIO
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, ndtr

from . import volume_detection as v

HERE = v.HERE.parent / "routes"
PLAN = "b4c2c2a896746c267bb4b53a2660372b7b2ae770658ee25f0e5570637cd40adb"
CONTROL = "8e71106165aa4bdd3a9a2f0e0552dc47991365a81f3522d0ff9d1422c5a1dc4a"
LAYOUT = "e405cfba3d026ebbaddd79eb966370fc1b37ac112e11d3eacdbd8bfb3aa9f9d1"
LAWS = ("independent", "logged", "one", "together", "ring", "sector")
GAP = 2e-11
MARGIN = 1e-7


def itineraries(rings, law):
    """One row per design, one column per group, last index per stop."""
    v.check(law in LAWS and rings > 0, "Unknown search or empty mask")
    sites = np.arange(12 * rings).reshape(rings, 12)
    if law in ("one", "together"):
        starts = list(product((0, 1), repeat=rings))
        routes = sites[:, :1] + (np.arange(12) + np.array(starts)[:, :, None]) % 12
        return ["s" + "".join(map(str, s)) for s in starts], routes.reshape(len(starts), -1, 2)
    if law in ("independent", "logged"):
        sites = sites.reshape(-1, 1)
    if law == "sector":
        sites = sites.T
    return ["all"], sites[None, :, :]


class Survey:
    """Truth m and unshifted rival n in standard deviations above the cutoff."""

    def __init__(self, m, n, groups, law):
        self.m, self.n = np.asarray(m), np.asarray(n)
        self.size = len(self.m)
        v.check(self.m.shape == self.n.shape == (self.size,) and self.size, "Need two profiles")
        v.check(law in LAWS and np.isfinite([self.m, self.n]).all(), "Unknown rule or nonfinite means")
        self.order = groups.reshape(len(groups), -1)
        v.check(self.order.shape[1] == self.size and np.all(np.sort(self.order) == np.arange(self.size)),
                "Each station must occur exactly once")
        self.law = law
        self.width = groups.shape[-1]
        v.check(law != "one" or self.width == 2, "One visit requires pairs")
        v.check(law not in ("logged", "independent") or self.width == 1, "Use singleton controls")

        self.detect = ndtr(self.m)
        self.pdf = np.exp(-self.m**2 / 2) / np.sqrt(2 * np.pi)
        self.offset = self.m - self.n
        log_a = log_ndtr(-self.m)[groups]
        a = np.exp(log_a)
        # A positive identifies a shared visit. Only the completely blank
        # group mixes unvisited and visited histories in that design.
        if law == "logged":
            self.weight = a / 2
            self.blank = 0.0
        elif law == "one":
            self.weight = np.zeros_like(a)
            self.blank = a.mean(axis=2)
        else:
            all_low = np.prod(a, axis=2)
            self.weight = (a - all_low[:, :, None]) / 2
            self.blank = (1 + all_low) / 2
        self.constant = self.terms(log_a)
        self.blank_delta = (self.blank - np.prod((1 + a) / 2, axis=2)
                            if law != "logged" else np.zeros(groups.shape[:2]))

    def terms(self, log_low, ids=None):
        """Expected log of the factors left after removing positive densities."""
        weight = self.weight if ids is None else self.weight[ids]
        if self.law == "logged":
            return (weight * log_low).sum(axis=(1, 2))
        if self.law == "one":
            log_blank = np.logaddexp(log_low[:, :, 0], log_low[:, :, 1]) - np.log(2)
        else:
            log_blank = np.logaddexp(0, log_low.sum(axis=2)) - np.log(2)
        blank = self.blank if ids is None else self.blank[ids]
        return (weight * log_low).sum(axis=(1, 2)) + (blank * log_blank).sum(axis=1)

    def quadratic(self, h):
        d = self.offset - np.asarray(h)[..., None]
        return ((self.pdf + self.detect * d / 2) * d).sum(axis=-1) / 2

    def loss(self, ids, h):
        """Score each listed itinerary at its own common shift."""
        low = log_ndtr(-self.n - np.asarray(h)[:, None])
        ordered = np.take_along_axis(low, self.order[ids], axis=1).reshape(len(ids), -1, self.width)
        ans = self.quadratic(h) + self.constant[ids] - self.terms(ordered, ids)
        v.check(np.isfinite(ans).all() and np.min(ans) >= -1e-10, "Invalid divergence")
        return ans

    def bracket(self, upper):
        # All rival log factors in terms() are nonpositive. The remaining
        # quadratic and the true log factors bound the loss from below.
        mass = self.detect.sum()
        v.check(mass > 0, "Detection probabilities underflow")
        centre = (np.dot(self.detect, self.offset) + self.pdf.sum()) / mass
        floor = self.quadratic(centre) + self.constant
        v.check((upper >= floor - 1e-10).all(), "Invalid quadratic bound")
        radius = 2 * np.sqrt((upper - floor + 1) / mass)
        return centre - radius, centre + radius


def profile(survey):
    """Batched chord search, with independent pruning for every pairing."""
    ids = np.arange(len(survey.order))
    shift = np.zeros(len(ids))
    best = survey.loss(ids, shift)
    fixed = best.copy()
    left, right = survey.bracket(best)
    lo, hi = survey.loss(ids, left), survey.loss(ids, right)
    # All surviving intervals at any level have the same depth. Once a
    # lower bound is within GAP of the incumbent this interval is settled.
    for _ in range(64):
        bound = np.minimum(lo, hi) - survey.size * (right - left) ** 2 / 8
        keep = (best[ids] - np.maximum(0, bound)) > GAP
        if not keep.any():
            return fixed, best, shift
        v.check(keep.sum() < 100000, "Unresolved search")
        ids, left, right, lo, hi = (x[keep] for x in (ids, left, right, lo, hi))
        mid = (left + right) / 2
        value = survey.loss(ids, mid)
        np.minimum.at(best, ids, value)
        improved = best[ids] == value
        shift[ids[improved]] = mid[improved]
        ids = np.tile(ids, 2)
        left, right = np.r_[left, mid], np.r_[mid, right]
        lo, hi = np.r_[lo, value], np.r_[value, hi]
    raise ValueError("Global minimum unresolved")


def compare_controls(scores, reference, key):
    for law, source in (("logged", "visits"), ("independent", "sparse")):
        expected = reference[(*key, source)]
        for metric in ("fixed", "minimum"):
            v.check(abs(scores[law][metric][0] - float(expected[metric])) < 1e-8, "Control mismatch")
    for law in LAWS:
        for metric in ("fixed", "minimum"):
            values = scores[law][metric]
            v.check(np.all(values <= scores["logged"][metric][0] + 1e-9), "Hidden visits beat the log")
        v.check(np.all(scores[law]["minimum"] <= scores[law]["fixed"] + 1e-10), "Scale fit failed")


def contrasts(A, B):
    """Range of A minus B, allowing separate starts or the same starts."""
    paired = A - B
    return dict(low=A.min() - B.max(), high=A.max() - B.min(),
                same_low=paired.min(), same_high=paired.max(),
                wins=int((paired > MARGIN).sum()), losses=int((paired < -MARGIN).sum()),
                ties=int((abs(paired) <= MARGIN).sum()))


def products():
    v.checked(HERE / "PLAN.md", PLAN)
    v.checked(Path(__file__).with_name("calibration_design.py"), LAYOUT)
    raw = v.checked(HERE.parent / "effort/surveys.csv", CONTROL)
    reference = {(int(r["layout"]), int(r["truth"]), r["mask"], r["experiment"]): r
                 for r in csv.DictReader(StringIO(raw.decode("ascii")))}
    data = v.fields()
    ranges, gaps, details = [], [], []
    for mask, truth in product(("all", "outer", "inner"), (1, 0)):
        meta = dict(mask=mask, truth=truth)
        results = {}
        for layout in v.SEEDS:
            m, n = [(np.array(data[layout, t][v.DESIGNS[mask]]) - v.CUTOFF) / v.SCATTER
                    for t in (truth, 1 - truth)]
            scores = results[layout] = {}
            for law in LAWS:
                names, groups = itineraries(len(m) // 12, law)
                survey = Survey(m, n, groups, law)
                fixed, minimum, h = profile(survey)
                scores[law] = dict(fixed=fixed, minimum=minimum)
                header = dict(**meta, layout=layout, rule=law)
                for i, name in enumerate(names):
                    details.append(dict(**header, starts=name, fixed=fixed[i], minimum=minimum[i], h=h[i]))
                for metric, values in scores[law].items():
                    # Numerical ties are common on the innermost rings. Choose
                    # the first witness within 1e-9 rather than rank roundoff.
                    low, high = values.min(), values.max()
                    first = names[np.argmax(values <= low + 1e-9)]
                    last = names[np.argmax(values >= high - 1e-9)]
                    diff = values - scores["independent"][metric][0]
                    ranges.append(dict(**header, metric=metric, count=len(values),
                                       low=low, start_low=first,
                                       high=high, start_high=last,
                                       above=int((diff > MARGIN).sum()),
                                       below=int((diff < -MARGIN).sum()),
                                       blank_min=survey.blank_delta.min(), blank_max=survey.blank_delta.max()))
            compare_controls(scores, reference, (layout, truth, mask))
        for law, metric, (a, b) in product(LAWS, ("fixed", "minimum"), combinations(v.SEEDS, 2)):
            delta = contrasts(results[a][law][metric], results[b][law][metric])
            gaps.append(dict(**meta, rule=law, metric=metric, a=a, b=b, **delta))
    return {"ranges": ranges, "gaps": gaps, "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory for summary and individual scores")
    args = parser.parse_args()
    tables = products()
    if args.out:
        args.out.mkdir(parents=True)
    for name, table in tables.items():
        if args.out:
            (args.out / (name + ".csv")).write_bytes(v.encoded(table))
        elif name != "details":
            v.verify(table, HERE / (name + ".csv"))
        print(f"{name}: {len(table)}")


if __name__ == "__main__":
    main()
