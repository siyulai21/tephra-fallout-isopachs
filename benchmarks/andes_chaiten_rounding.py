"""Identify allowable β depths directly from displayed load and percentage labels.

All feasibility decisions are rational. The inputs exclude the reconstructed size
counts, workbook, assumed sieve widths, and nominal particle density.
"""

import argparse
import csv
import hashlib
import io
from fractions import Fraction as Q
from itertools import product
import json
from math import ceil, floor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/audits/chaiten-2008"
FOLDER = AUDIT / "rounding"
PATHS = (
    AUDIT / "loads/distribution.csv",
    AUDIT / "loads/linked.csv",
    ROOT / "data/sources/chaiten-2008/Alfano-thesis-cells.csv",
)
# Uncertainty below and above a whole kg/m² label, respectively.
RULES = {
    "direct": (Q(1, 2), Q(1, 2)),
    "double": (Q(11, 20), Q(9, 20)),
    "either": (Q(11, 20), Q(1, 2)),
    "one-unit": (Q(1), Q(1)),
}
TARGETS = ("F23", "F43")
FINE = Q(1, 20)
NOMINAL = Q(1250)


def csv_rows(path):
    return csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig")))


def inputs():
    displayed = {}
    for row in csv_rows(PATHS[0]):
        key = row["station"]
        if key in displayed:
            raise ValueError("Repeated distribution")
        displayed[key] = [Q(row[f"phi_{p}"]) for p in range(-5, 12)]
    labels, depths = {}, {}
    for row in csv_rows(PATHS[1]):
        if row["panel"] not in ("6b", "6c", "6d"):
            continue
        key = row["station"], row["panel"]
        if key in labels or row["nearest_label"] != "yes":
            raise ValueError("Ambiguous label")
        labels[key] = Q(row["printed"])
    for row in csv_rows(PATHS[2]):
        key = row["station"]
        if row["table"] in ("A3.5", "A3.6") and key in displayed and row["loci"] == "β" and row["printed_cm"]:
            if key in depths:
                raise ValueError("Repeated β reading")
            depths[key] = Q(row["printed_cm"])
    if (
        len(labels) != 66
        or len(depths) != 20
        or set(displayed) - set(depths) != set(TARGETS)
        or len(displayed) != 22
    ):
        raise ValueError("Require 20 displayed β controls and two candidates")
    return {s: (row, [labels[s, p] for p in ("6b", "6c", "6d")]) for s, row in displayed.items()}, depths


def groups(percent):
    """Exact range of each independent sum before the unit-sum constraint."""
    if len(percent) != 17 or any(p < 0 or p > 100 for p in percent):
        raise ValueError("Expected seventeen printed weight percentages")
    answer = []
    for bins in (percent[:5], percent[5:10], percent[10:]):
        lo = sum(max(Q(), p - Q(1, 200)) for p in bins) / 100
        hi = sum(min(Q(100), p + Q(1, 200)) for p in bins) / 100
        answer.append((lo, hi))
    return answer


def total_range(parts, loads):
    """Eliminate component loadings by intersecting boxes on the simplex sum.

    parts are fractional intervals [a,b]. loads are kg/m² intervals [l,u].
    At a proposed total x, each real component can occupy [max(l,a*x),min(u,b*x)].
    Enumerating all endpoint choices enforces the sum exactly.
    """
    if len(parts) != len(loads) or not loads:
        raise ValueError("Unmatched components")
    if any(a < 0 or a > b for a, b in [*parts, *loads]):
        raise ValueError("Negative or reversed bound")
    lo, hi = sum(p[0] for p in loads), sum(p[1] for p in loads)
    if hi <= 0:
        raise ValueError("No positive total")
    if sum(p[0] for p in parts) > 1 or sum(p[1] for p in parts) < 1:
        return None
    for (a, b), (l, u) in zip(parts, loads, strict=True):
        if not b and l:
            return None
        if b:
            lo = max(lo, l / b)
        if a:
            hi = min(hi, u / a)
    for take in product([False, True], repeat=len(parts)):
        # Sum of lower choices <= x. Sum of upper choices >= x.
        for i in range(2):
            rhs = sum(p[i] for p, t in zip(loads, take, strict=True) if t)
            coefficient = 1 - sum(p[i] for p, t in zip(parts, take, strict=True) if not t)
            if i == 0:
                if coefficient > 0:
                    lo = max(lo, rhs / coefficient)
                elif rhs:
                    return None
            elif coefficient > 0:
                hi = min(hi, rhs / coefficient)
    if hi < lo or hi <= 0:
        return None
    return Q(lo), Q(hi)


def loading(percent, labels, rule):
    left, right = RULES[rule]
    ranges = [(max(Q(), m - left), m + right) for m in labels[:2]]
    ranges.append((max(Q(), labels[2] - FINE), labels[2] + FINE))
    return total_range(groups(percent), ranges)


def intersection(ranges):
    if not ranges or None in ranges:
        return None
    lo, hi = max(a for a, _ in ranges), min(b for _, b in ranges)
    return (lo, hi) if lo <= hi else None


def density(load, cm):
    if not load:
        return None
    if cm <= 0:
        raise ValueError("Need a positive depth")
    return tuple(x * 100 / cm for x in load)


def compatible_pairs(loads, common):
    if common is None or any(loads[s] is None for s in TARGETS):
        return []
    low, high = common
    if low <= 0:
        raise ValueError("A positive common conversion is required")
    possible = {}
    for key in TARGETS:
        l, u = loads[key]
        possible[key] = range(max(1, ceil(1000 * l / high)), floor(1000 * u / low) + 1)
    pairs = []
    for x, y in product(*(possible[s] for s in TARGETS)):
        joint = intersection([common, density(loads["F23"], Q(x, 10)), density(loads["F43"], Q(y, 10))])
        if joint is not None:
            pairs.append(dict(F23_mm=x, F43_mm=y, low=str(joint[0]), high=str(joint[1])))
    return pairs


def fact(ranges):
    return [str(x) for x in ranges] if ranges else None


def build():
    raw, depths = inputs()
    stream = io.StringIO()
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(
        (
            "rule",
            "station",
            "beta_mm",
            "load_min_kg_m2",
            "load_max_kg_m2",
            "density_min_kg_m3",
            "density_max_kg_m3",
            "fits_1250",
        )
    )
    summary = {
        "sources": {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in PATHS
        },
        "rules": {},
    }
    for rule in RULES:
        loads = {s: loading(*values, rule) for s, values in raw.items()}
        domains = {s: density(loads[s], h) for s, h in depths.items()}
        for key in sorted(raw):
            load = loads[key]
            allowed = domains.get(key)
            yes = bool(allowed and allowed[0] <= NOMINAL <= allowed[1]) if key in domains else ""
            out.writerow(
                (
                    rule,
                    key,
                    str(10 * depths[key]) if key in depths else "",
                    *(fact(load) or ["", ""]),
                    *(fact(allowed) or ["", ""]),
                    yes,
                )
            )
        common = intersection(list(domains.values()))
        bad = [k for k, p in domains.items() if not (p and p[0] <= NOMINAL <= p[1])]
        nominal = (NOMINAL, NOMINAL) if not bad else None
        trials = {}
        for omitted in sorted(domains):
            subset = intersection([v for k, v in domains.items() if k != omitted])
            trials[omitted] = dict(common=fact(subset), pairs=compatible_pairs(loads, subset))
        summary["rules"][rule] = dict(
            common=fact(common),
            nominal_failures=sorted(bad),
            nominal_pairs=compatible_pairs(loads, nominal),
            pairs=compatible_pairs(loads, common),
            omit=trials,
        )
    return {"identified.csv": stream.getvalue(), "joint.json": json.dumps(summary, indent=2) + "\n"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, output in build().items():
        path = FOLDER / name
        if args.verify:
            if path.read_bytes() != output.encode():
                raise ValueError(f"Rounding analysis differs at {path}")
        else:
            path.write_bytes(output.encode())


if __name__ == "__main__":
    main()
