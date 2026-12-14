"""Pair-event uncertainty from marginals, before and after joint calculations.

This module has no access to a field archive. The first comparison uses
only the published one-location intervals. All contrasts use P minus Q.
"""
import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from math import asin, erf, isfinite, pi, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"comparisons/wrapped-angular-covariance"
SITE = BASE/"calibration/screen/marginals"
DESIGN = BASE/"enco-joint/design.md"
INPUTS = {
    DESIGN: "5917504435234bb98ac03d52a8f08cb8a3b82e006586df3d92595d6bf410e01b",
    SITE/"sites.csv": "b7f2fa460b4c560697859813b8b396e087c40040ea1b1b502847b900b6acd8cd",
    SITE/"thresholds.csv": "6711c41e76624a3bf52cb247e27ccf2a326ed36a3836106adb949a0444f70687",
    SITE/"adjusted/thresholds.csv": "01f69519524aeefcc5e3f2b202253a764a32829e7d9ef70fc45ff9f9416e2f0c",
}
SURVEYS = ("mocho-enco", "mocho-huilo", "sakurajima-satsuma")
ROLES = ("near-measured", "far-measured", "vent", "angular-gap", "exterior-gap")
CUTS = ("0.5-cm", "2-cm", "8-cm", "32-cm", "q0.025", "q0.5", "q0.975")
THRESHOLDS = (("010", .01), ("025", .025))
TOL = 1.e-8


@dataclass(frozen=True)
class Band:
    low: float
    high: float

    def __post_init__(self):
        if not isfinite(self.low) or not isfinite(self.high) or self.low > self.high:
            raise ValueError("Nonfinite or reversed endpoints")

    def probability(self):
        if self.low < 0. or self.high > 1.:
            raise ValueError("Not a probability interval")
        return self

    def complement(self):
        self.probability()
        return Band(1.-self.high, 1.-self.low)

    def absolute(self):
        return Band(max(0., self.low, -self.high), max(abs(self.low), abs(self.high)))

    def __sub__(self, other):
        return Band(self.low-other.high, self.high-other.low)

    def intersect(self, other):
        return Band(max(self.low, other.low), min(self.high, other.high))

    def tag(self, prefix):
        return {prefix+"_low": self.low, prefix+"_high": self.high}

    def sign(self):
        return "positive" if self.low > TOL else "negative" if self.high < -TOL else "open"

    def size(self, t):
        a = self.absolute()
        return "below" if a.high < t-TOL else "above" if a.low > t+TOL else "open"


def point(x):
    return Band(float(x), float(x))


def maximum_product(a, b):
    """Maximize min(x,y)*(1-max(x,y)) over a rectangle.

    On x<y the expression increases in x and decreases in y. If the
    intervals overlap, maximize on the diagonal nearest 1/2.
    """
    if a.high < b.low:
        return a.high*(1.-b.low)
    if b.high < a.low:
        return b.high*(1.-a.low)
    x = min(max(.5, a.low, b.low), a.high, b.high)
    return x*(1.-x)


def frechet(a, b):
    a.probability()
    b.probability()
    independent = Band(a.low*b.low, a.high*b.high)
    # ab ≥ a+b-1 exactly. Keep the independent lower endpoint as a
    # floating-point check and fallback at equality near a unit margin.
    lower = max(0., a.low+b.low-1.)
    if lower > independent.low+1.e-14 or independent.high > min(a.high, b.high):
        raise ArithmeticError("Independent labels outside marginal limits")
    joint = Band(min(lower, independent.low), min(a.high, b.high))
    # Complement the second margin to turn minimum covariance into
    # negative maximum covariance.
    dependence = Band(-maximum_product(a, b.complement()), maximum_product(a, b))
    return {"i": independent, "j": joint, "d": dependence}


def law(a, b, j=None, h=None, l=None):
    """Construct the three dependence contributions, honoring shared labels."""
    out = frechet(a, b)
    if j is None and h is None and l is None:
        return out
    if any(x is None for x in (j, h, l)):
        raise ValueError("Incomplete dependence components")
    j, h, l = [out["j"].intersect(x.probability()) for x in (j, h, l)]
    return dict(i=out["i"], j=j, d=out["d"].intersect(j-out["i"]), l=l, h=h,
                label=l-out["i"], completion=h-l, residual=j-h)


def pair(p, q, pa, pb, qa, qb):
    """Record signed, absolute and hidden-change decisions for one query."""
    if set(p) != set(q):
        raise ValueError("Different dependence definitions")
    values = {}
    for name in p:
        change = p[name]-q[name]
        for kind, band in (("p", p[name]), ("q", q[name]), ("delta", change),
                           ("abs", change.absolute())):
            values.update(band.tag(kind+"_"+name))
        values["sign_"+name] = change.sign()
    a, b = pa-qa, pb-qb
    values.update(a.tag("delta_a"))
    values.update(b.tag("delta_b"))
    values.update(a.absolute().tag("abs_a"))
    values.update(b.absolute().tag("abs_b"))
    for suffix, cutoff in THRESHOLDS:
        small = (a.size(cutoff), b.size(cutoff))
        values["local_"+suffix] = ("below" if small == ("below", "below") else
                                  "above" if "above" in small else "open")
        for key in ("j", "d"):
            size = (p[key]-q[key]).size(cutoff)
            values["size_"+key+"_"+suffix] = size
            hidden = ("yes" if size == "above" and small == ("below", "below") else
                      "no" if size == "below" or "above" in small else "open")
            values["hidden_"+key+"_"+suffix] = hidden
    return values


def controls():
    """Analytic median examples with exactly equal marginal probabilities."""
    half = point(.5)
    rows = []
    for name, effect in (("residual", asin(.9)/(2.*pi)),
                         ("label", (.5*erf(1./sqrt(2.)))**2)):
        def setup(sign):
            coherent = point(.25+sign*effect)
            shared = coherent if name == "label" else point(.25)
            return law(half, half, coherent, shared, shared)

        rows.append(dict(example=name, exact=2.*effect,
                         **pair(setup(1), setup(-1), half, half, half, half)))
    return rows


def load(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def archive():
    for path, expected in INPUTS.items():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Different archive or registered design at "+str(path))
    sites = load(SITE/"sites.csv")
    original = load(SITE/"thresholds.csv")
    adjusted = load(SITE/"adjusted/thresholds.csv")
    data = {}
    for slug in SURVEYS:
        records = [x for x in sites if x["survey"] == slug]
        if tuple(x["role"] for x in records) != ROLES:
            raise ValueError("Different role order")
        items = {}
        for role in ROLES:
            initial, revised = [[x for x in t if (x["survey"], x["role"]) == (slug, role)]
                                for t in (original, adjusted)]
            if any(tuple(x["threshold"] for x in table) != CUTS for table in (initial, revised)):
                raise ValueError("Different threshold order")
            for a, b in zip(initial, revised, strict=True):
                if (a["status"] != "complete" or b["empty"] != "False" or b["invalid_packet"] != "False"
                        or a["kind"] != b["kind"]
                        or a["kind"] != ("fixed" if a["threshold"].endswith("-cm") else "quantile")
                        or float(a["packet"]) != float(b["packet_centre"])
                        or float(a["log_threshold_cm"]) != float(b["log_threshold_cm"])):
                    raise ValueError("Unresolved or incompatible archived estimate")
                p = Band(float(b["full_lower"]), float(b["full_upper"])).complement()
                q = Band(float(b["packet_lower"]), float(b["packet_upper"])).complement()
                if (abs((p-q).low+float(b["upper"])) > TOL
                        or abs((p-q).high+float(b["lower"])) > TOL):
                    raise ArithmeticError("One-site CDF to survival direction")
                items[role, a["threshold"]] = (a, p, q)
        data[slug] = (records, items)
    return data


def stamp(slug, a, b, t):
    return dict(slug=slug, first=a, second=b, threshold=t,
                kind="fixed" if t.endswith("-cm") else "quantile")


def collect(archive):
    rows = []
    for slug, (_, items) in archive.items():
        for a, b in combinations(ROLES, 2):
            for t in CUTS:
                _, pa, qa = items[a, t]
                _, pb, qb = items[b, t]
                rows.append(dict(**stamp(slug, a, b, t),
                                 **pair(law(pa, pb), law(qa, qb), pa, pb, qa, qb)))
    return rows


def summary(rows):
    results = []
    for slug in SURVEYS:
        for group in ("fixed", "quantile", *CUTS):
            selected = [r for r in rows if r["slug"] == slug and group in (r["kind"], r["threshold"])]
            if len(selected) != (40 if group == "fixed" else 30 if group == "quantile" else 10):
                raise ValueError("Missing pair summaries")
            for key in ("j", "d"):
                for suffix, t in THRESHOLDS:
                    counts = {name: sum(r["size_"+key+"_"+suffix] == name for r in selected)
                              for name in ("above", "below", "open")}
                    hidden = {"hidden_"+name: sum(r["hidden_"+key+"_"+suffix] == name for r in selected)
                              for name in ("yes", "no", "open")}
                    results.append(dict(slug=slug, group=group, quantity=key, cutoff=t, count=len(selected),
                                        max_low=max(r["abs_"+key+"_low"] for r in selected),
                                        max_high=max(r["abs_"+key+"_high"] for r in selected),
                                        **counts, **hidden))
    return results


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(exist_ok=True, parents=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty destination")
    rows = collect(archive())
    save(output/"earlier.csv", rows)
    save(output/"earlier-summary.csv", summary(rows))
    save(output/"analytic.csv", controls())
    paths = [*INPUTS, Path(__file__).resolve()]
    sources = [dict(path=p.relative_to(ROOT).as_posix(), sha256=sha256(p.read_bytes()).hexdigest())
               for p in paths]
    save(output/"earlier-sources.csv", sources)
    print(len(rows), "historical marginal-only comparisons")


if __name__ == "__main__":
    main()
