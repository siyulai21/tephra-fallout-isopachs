"""Recompute Nicholson Appendix B mass, curve and summary checks.

    python -S -m benchmarks.aniakchak_1931_sieve

No sample or fit is edited. --write regenerates derived tables only.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from statistics import median

from . import aniakchak_1931_sieve_field as field
from . import aniakchak_1931_sieve_figure as plot
from .aniakchak_1931_sieve_mass import (
    CUTS, RULES, F_row, Sample, curve_row, distribution, implied, mass_balance, pan_boundary,
    passing,
)
from .aniakchak_1931_sieve_quantiles import (
    METHODS, SUPPORT, TARGETS, interpolated_sorting_rows, phi, quantile_rows, quantiles,
    sorting, sorting_row,
)
from .aniakchak_1931_sieve_sources import check, exposure, require, verify


def decimal(x):
    with localcontext() as ctx:
        ctx.prec = 30
        return Decimal(x.numerator)/Decimal(x.denominator)


def show(x):
    if x is None:
        return ""
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, (Q, Decimal)):
        value = decimal(x) if isinstance(x, Q) else x
        # Score before output rounding. Keep enough digits for small
        # between-rule discrepancies near the half-place tolerance.
        return f"{value:.9f}"
    return x


def shown(rows):
    return [{k: show(v) for k, v in r.items()} for r in rows]


def difference(a, b):
    return None if a is None or b is None else b-a


def paired(s, picks):
    """Positive shifts mean more after squaring. Use shared closed support."""
    a, b = distribution(s, "raw_S"), distribution(s, "squared_S")
    require(a and b, f"Check mass support {s.page}")
    raw = [phi(q, "closed") for q in picks["raw_S"]]
    scaled = [phi(q, "closed") for q in picks["squared_S"]]
    d = difference(raw[2], scaled[2])
    with localcontext() as ctx:
        ctx.prec = 30
        ratio = Decimal(2)**(-decimal(d)) if d is not None else None
    return dict(
        raw_pan_pct=100*a[-1], squared_pan_pct=100*b[-1], d_pan_pp=100*(b[-1]-a[-1]),
        raw_F_pct=100*passing(a, 11), squared_F_pct=100*passing(b, 11),
        d_F_pp=100*(passing(b, 11)-passing(a, 11)),
        raw_md_phi=raw[2], squared_md_phi=scaled[2], d_md_phi=d, diameter_ratio=ratio,
        raw_sorting_phi=sorting(raw), squared_sorting_phi=sorting(scaled),
        d_sorting_phi=difference(sorting(raw), sorting(scaled)),
        **{f"d_q{t}_phi": difference(x, y)
           for t, x, y in zip(TARGETS, raw, scaled, strict=True) if t != 50},
    )


def calculate(samples):
    out = defaultdict(list)
    for s in samples:
        page = dict(page=s.page, id=s.label, exposure=exposure(s.page))
        out["mass"].append({**page, **mass_balance(s)})
        factors = implied(s)
        require(factors is not None, f"Reassess relative factor at {s.page}")
        out["required"].append({**page, **factors})
        out["boundary"].append({**page, **pan_boundary(s)})
        for rule in RULES:
            out["curves"].append({**page, **curve_row(s, rule)})
        for rule in RULES+("printed",):
            for first in CUTS:
                out["passing"].append({**page, **F_row(s, rule, first)})
        picks = {k: quantiles(s, k) for k in METHODS}
        out["quantiles"].extend({**page, **r} for r in quantile_rows(s, picks))
        out["signs"].append({**page, **sorting_row(s)})
        out["sorting"].extend({**page, **r} for r in interpolated_sorting_rows(s, picks))
        out["paired"].append({**page, **paired(s, picks)})
    return dict(out)


def groups(page):
    """Full census, original disclosure groups and post-reading controls."""
    yield "all"
    yield exposure(page)
    if page != 174:
        yield "omit-16E"
    if page != 196:
        yield "omit-16EE"
    if page not in (174, 196):
        yield "omit-both"


def split_by_cohort(data):
    grouped = {}
    for name, results in data.items():
        for r in results:
            for group in groups(r["page"]):
                grouped.setdefault(group, defaultdict(list))[name].append(r)
    return grouped


def worst(rows, err):
    pairs = [(abs(r[err]), r["page"]) for r in rows if r[err] is not None]
    if not pairs:
        return "", ""
    error = max(x for x, _ in pairs)
    return error, min(page for x, page in pairs if x == error)


def count(rows, key):
    return sum(r[key] is True for r in rows)


def curve_summary(rows):
    for rule in RULES:
        chosen = [r for r in rows if r["rule"] == rule]
        error, page = worst(chosen, "signed_worst_pp")
        perr, ppage = worst(chosen, "pan_error_pp")
        yield dict(
            rule=rule, pages=len(chosen), unscored=sum(not r["n"] for r in chosen),
            cells=sum(r["n"] for r in chosen), hits=sum(r["matches"] for r in chosen),
            hits_to_3_5=sum(r["matches_to_3_5"] for r in chosen),
            complete=count(chosen, "matches_all"), worst_pp=error, worst_page=page,
            cells_shared_raw=sum(r["shares_raw_cells"] or 0 for r in chosen),
            cells_shared_square=sum(r["shares_square_cells"] or 0 for r in chosen),
            pan_hits=count(chosen, "pan_match"), pan_interval=count(chosen, "pan_interval"),
            pan_compatible_with_c18=count(chosen, "pan_from_c18_match"),
            pan_worst_pp=perr, pan_worst_page=ppage,
            pan_shared_raw=count(chosen, "shares_raw_pan"),
            pan_shared_square=count(chosen, "shares_square_pan"),
            complete_and_pan=count(chosen, "both_renderings"),
        )


def score(rows, stem, err, interval=None):
    supported = sum(r[stem] is not None for r in rows)
    error, page = worst(rows, err)
    return dict(
        pages=len(rows), supported=supported, unscored=len(rows)-supported,
        matches=count(rows, stem), interval=count(rows, interval) if interval else None,
        worst=error, worst_page=page,
    )


def stats(data):
    for rule in RULES+("printed",):
        for i in CUTS:
            chosen = [r for r in data["passing"] if r["rule"] == rule and r["first_index"] == i]
            margin = "interval" if rule != "printed" else None
            yield dict(
                statistic="F_pct", rule=rule, detail=f"from_index_{i}",
                **score(chosen, "match", "error_pp", margin),
            )
    for rule in METHODS:
        for target in TARGETS:
            rows = [r for r in data["quantiles"] if r["rule"] == rule and r["target"] == target]
            for mode in SUPPORT:
                yield dict(
                    statistic=f"q{target}_phi", rule=rule, detail=mode,
                    **score(rows, mode+"_match", mode+"_err_phi"),
                )
    for name in ("plus", "difference"):
        yield dict(
            statistic=name+"_phi", rule="reported_quantiles", detail="reported",
            **score(data["signs"], name+"_match", name+"_err_phi", name+"_interval"),
        )
        for method in METHODS:
            for mode in SUPPORT:
                rows = [r for r in data["sorting"]
                        if r["rule"] == method and r["support"] == mode]
                yield dict(
                    statistic=name+"_phi", rule=method, detail=mode,
                    **score(rows, name+"_match", name+"_err_phi"),
                )


def landmarks(rows):
    """Unweighted descriptions of the enumerated readings. No sampling errors."""
    for field_name in rows[0]:
        if not field_name.startswith("d_") and field_name != "diameter_ratio":
            continue
        pairs = [(r[field_name], r["page"]) for r in rows if r[field_name] is not None]
        if not pairs:
            continue
        low, high = min(pairs)[0], max(pairs)[0]
        yield dict(
            metric=field_name, total=len(rows), paired=len(pairs), low=low,
            low_page=min(p for x, p in pairs if x == low), median=median(x for x, p in pairs),
            high=high, high_page=min(p for x, p in pairs if x == high),
        )


def reports():
    samples = [Sample.from_row(r) for r in check()]
    data = calculate(samples)
    for key, rows in data.items():
        yield key, rows
    grouped = split_by_cohort(data)
    for name, f in (("curve-summary", lambda d: curve_summary(d["curves"])),
                    ("scores", stats), ("shifts", lambda d: landmarks(d["paired"]))):
        yield name, [dict(cohort=group, **row)
                     for group, entries in sorted(grouped.items()) for row in f(entries)]


def run(write=False):
    field.run(write)
    plot.verify(write)
    for name, rows in reports():
        verify(name, shown(rows), write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate derived tables")
    args = parser.parse_args()
    run(args.write)
    print("Checked Appendix B arithmetic, links and consequences")


if __name__ == "__main__":
    main()
