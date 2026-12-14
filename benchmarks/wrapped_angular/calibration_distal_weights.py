"""Exact fractions for tail imbalance, grouped summaries and opposite-endpoint contrasts."""

from collections import defaultdict
from fractions import Fraction
from statistics import fmean

from .calibration_distal import POPULATIONS, TOLERANCE, require, row_score


FIELDS = ("high_lo", "high_hi", "low_lo", "low_hi", "imbalance_lo", "imbalance_hi")
MARGINS = (0., TOLERANCE)
WEIGHTS = ("row", "survey", "named", "broad")


def collect(rows, *keys):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in keys)].append(row)
    return buckets


def scored(row, margin):
    return dict(eruption=row["eruption"], fold=row["fold"], named=row["named"], broad=row["broad"],
                target=1, reference=0, unit="row", log_ratio=row["log_ratio_at_report"],
                tails=row_score(row, margin))


def mean(rows):
    """An empty group has no mean. A missing log ratio never implies zero error."""
    if not rows:
        return None
    vectors = zip(*(r["tails"] for r in rows), strict=True)
    values = tuple(Fraction(sum(column), len(rows)) for column in vectors)
    require(values[4] == values[0]-values[3] and values[5] == values[1]-values[2],
            "Inconsistent directions")
    errors = [r["log_ratio"] for r in rows]
    return dict(tails=values, log_ratio=None if None in errors else fmean(errors))


def contrast(target, reference):
    """The two groups have disjoint rows, so each difference can use opposite endpoints."""
    if target is None or reference is None:
        return None
    values = tuple(target["tails"][i]-reference["tails"][i ^ 1] for i in range(6))
    a, b = target["log_ratio"], reference["log_ratio"]
    return dict(tails=values, log_ratio=None if a is None or b is None else a-b)


def collapse(rows, *keys):
    """Average equally by group and preserve labels for the next level of nesting."""
    units = []
    for _, members in sorted(collect(rows, *keys).items()):
        unit = mean(members)
        for key in ("eruption", "named", "broad"):
            values = {row[key] for row in members}
            unit[key] = members[0][key] if len(values) == 1 else None
        units.append(unit)
    return units


def hierarchy(rows):
    folds = collapse(rows, "eruption", "fold")
    surveys = collapse(folds, "eruption")
    return dict(row=rows, survey=surveys, named=collapse(surveys, "named"), broad=collapse(surveys, "broad"))


def direction(a, b):
    require(a <= b, "Reversed interval")
    if a == b == 0:
        return "zero"
    if a > 0:
        return "positive"
    if b < 0:
        return "negative"
    return "includes_zero"


def metrics(values):
    if values is None:
        return dict(**dict.fromkeys(FIELDS), log_ratio=None, direction="empty")
    tails = values["tails"]
    return dict(**dict(zip(FIELDS, map(float, tails), strict=True)), log_ratio=values["log_ratio"],
                direction=direction(*tails[-2:]))


def denominators(rows):
    return dict(target=sum(r["target"] for r in rows), reference=sum(r["reference"] for r in rows),
                matched_cells=sum(r["unit"] == "pair" for r in rows),
                folds=len({(r["eruption"], r["fold"]) for r in rows}),
                surveys=len({r["eruption"] for r in rows}), named_groups=len({r["named"] for r in rows}),
                broad_groups=len({r["broad"] for r in rows}))


def deletions(numerators):
    """Minimum number of whole groups to drop to permit or force a nonpositive mean."""
    total = sum(numerators)
    for k, x in enumerate(sorted(numerators, reverse=True)):
        if total <= 0:
            return k
        total -= x
    return None


def summarize(rows, roster, keys, weights=WEIGHTS):
    """Summaries and each single deletion, including groups with no eligible row here."""
    weighted = hierarchy(rows)
    for rule in weights:
        level = "broad" if rule == "broad" else "named"
        units = weighted[rule]
        labels = sorted({r[level] for r in roster})
        for label in [None, *labels]:
            kept = [r for r in rows if r[level] != label]
            active = [r for r in units if r[level] != label]
            stats = mean(active)
            require(bool(kept) == bool(active), "Inconsistent deletion")
            low = high = None
            if label is None and rule in {"named", "broad"}:
                low, high = (deletions([r["tails"][i] for r in units]) for i in (4, 5))
            yield dict(**keys, weight=rule, omitted=label, removed=len(rows)-len(kept),
                       units=len(active), **denominators(kept), **metrics(stats),
                       k_possible=low, k_forced=high)


def profile(rows, keys, roster):
    """Preserve every survey and source denominator, including inactive groups."""
    weighted = hierarchy(rows)
    for rule, field in (("survey", "eruption"), ("named", "named"), ("broad", "broad")):
        units = {row[field]: row for row in weighted[rule]}
        grouped = collect(rows, field)
        for name in sorted({r[field] for r in roster}):
            members = grouped[name,]
            yield dict(**keys, weight=rule, group=name, **denominators(members), **metrics(units.get(name)))


def primary(sites):
    tables = {"summaries": [], "profiles": [], "omissions": []}
    beyond = [r for r in sites if r["radial"] in ("near", "far")]
    for population, kinds in POPULATIONS.items():
        for margin in MARGINS:
            keys = dict(population=population, margin=margin)
            rows = [scored(r, margin) for r in beyond if r["kind"] in kinds]
            for entry in summarize(rows, sites, keys):
                tables["summaries" if entry["omitted"] is None else "omissions"].append(entry)
            tables["profiles"].extend(profile(rows, keys, sites))
    return tables
