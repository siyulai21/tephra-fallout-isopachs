"""Paired reporting comparisons. Recover every contrast from survey decisions."""

import base64
from itertools import product
from math import isfinite

import numpy as np
from scipy.special import betaincinv

from .volume_diffuse_calc import check
from .volume_reporting import BATCH, ERROR, KEYS, MASKS, MODELS, N, REPORTS, SEEDS, outcomes

FAMILY = 504
ALPHA = 0.05 / FAMILY
TRUTHS = (0, 1)
DIRECTIONS = ("first", "second")


def edges():
    for mask, model in product(MASKS, MODELS):
        for a, b in (("floor", "exact"), ("both", "floor")):
            yield "report", (mask, a, model), (mask, b, model)
    for mask, mode in product(MASKS, REPORTS):
        for a, b in (("independent", "shared"), ("shared", "oracle")):
            yield "prior", (mask, mode, a), (mask, mode, b)
    for mode, model in product(REPORTS, MODELS):
        yield "extent", ("uncensored", mode, model), ("truncated", mode, model)


EDGES = tuple(edges())


def collapse(odds, truth):
    """Retain nominal outcomes losslessly, with sparse uncertainty and ties."""
    z = np.stack([odds[k] for k in KEYS])
    check(z.shape == (len(KEYS), BATCH), "Incomplete decisions")
    wrong, lo, hi = outcomes(z, truth)
    return dict(
        wrong=base64.b64encode(np.packbits(wrong).tobytes()).decode("ascii"),
        unresolved=np.flatnonzero(lo != hi).tolist(),
        ties=np.flatnonzero(z == 0).tolist(),
        min_abs_odds=float(np.min(np.abs(z))),
    )


def restore(record, truth):
    raw = base64.b64decode(record["wrong"], validate=True)
    y = np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).astype(bool)
    check(y.size == BATCH * len(KEYS), "Wrong bit count")
    minimum = record["min_abs_odds"]
    check(isfinite(minimum) and minimum >= 0, "Invalid odds gap")
    masks = []
    for name, bound in (("unresolved", ERROR), ("ties", 0.0)):
        ix = record[name]
        check(ix == sorted(set(ix)) and all(type(i) is int and 0 <= i < y.size for i in ix), "Bad indices")
        check(bool(ix) == (minimum <= bound), "Inconsistent decision margin")
        mask = np.zeros_like(y)
        mask[ix] = True
        masks.append(mask)
    u, tie = masks
    check(np.all(u[tie]) and np.all(y[tie] == bool(truth)), "Inconsistent ties")
    return np.stack([y, y & ~u, y | u, tie]).reshape(4, len(KEYS), BATCH)


def switches(a, b):
    """Wrong only under a. The error could occur if a might err and b could be right."""
    return np.stack([a[0] & ~b[0], a[1] & ~b[2], a[2] & ~b[1]])


def interval(lo, hi, n=N):
    """Bonferroni family, including every directional discordance."""
    check(0 <= lo <= hi <= n and n > 0, "Incompatible count range")
    l = 0.0 if lo == 0 else float(betaincinv(lo, n - lo + 1, ALPHA / 2))
    h = 1.0 if hi == n else float(betaincinv(hi + 1, n - hi, 1 - ALPHA / 2))
    check(0 <= l <= lo / n <= hi / n <= h <= 1, "Invalid Clopper-Pearson limits")
    return l, h


def summarize(series):
    """Point estimate uses strict odds sign. Bounds allow either sign near zero."""
    check(series.shape == (3, N) and series.dtype == bool, "Bad example count")
    check(np.all(series[1] <= series[0]) and np.all(series[0] <= series[2]), "Impossible errors")
    point, lo, hi = map(int, series.sum(axis=1))
    lower, upper = interval(lo, hi)
    return dict(count=point, minimum=lo, maximum=hi, estimate=point / N, lo=lower, hi=upper)


def difference(first, second):
    return {
        "estimate": first["estimate"] - second["estimate"],
        "lo": first["lo"] - second["hi"],
        "hi": first["hi"] - second["lo"],
    }


def rates(layout, truth, record, analytical):
    labels = ("mask", "report", "model")
    probs = []
    contrasts = []
    for index, key in enumerate(KEYS):
        result = summarize(record[:3, index])
        ties = int(record[3, index].sum())
        unsure = result["maximum"] - result["minimum"]
        check(ties <= unsure, "More ties than unresolved")
        p0 = analytical[(layout, truth, key)] if key[1] == "exact" else None
        if p0 is not None:
            check(0 <= p0 <= 1, "Bad analytical risk")
        probs.append(
            dict(
                layout=layout,
                truth=truth,
                **dict(zip(labels, key, strict=True)),
                n=N,
                ties=ties,
                unresolved=unsure,
                **result,
                analytic=p0,
                contains=None if p0 is None else result["lo"] <= p0 <= result["hi"],
            )
        )
    for kind, first, second in EDGES:
        a = record[:, KEYS.index(first)]
        b = record[:, KEYS.index(second)]
        plus = summarize(switches(a, b))
        minus = summarize(switches(b, a))
        check(plus["count"] - minus["count"] == int(a[0].sum()) - int(b[0].sum()), "Switch imbalance")
        row = dict(
            layout=layout,
            truth=truth,
            axis=kind,
            first="/".join(first),
            second="/".join(second),
            n=N,
            **difference(plus, minus),
        )
        for direction, table in zip(DIRECTIONS, (plus, minus), strict=True):
            row.update({direction + "_" + k: v for k, v in table.items()})
        contrasts.append(row)
    return probs, contrasts


def tables(archive, analytical):
    risks = []
    paired = []
    for layout, truth in product(SEEDS, TRUTHS):
        record = np.concatenate(
            [
                restore(unit["truths"][truth]["decisions"], truth)
                for unit in archive
                if unit["layout"] == layout
            ],
            axis=2,
        )
        p, d = rates(layout, truth, record, analytical)
        risks.extend(p)
        paired.extend(d)
    check(len(risks) == 108 and len(paired) == 198 and len(risks) + 2 * len(paired) == FAMILY, "Family size")
    avg = []
    for layout, (mask, report, model) in product(SEEDS, KEYS):
        rows = [
            r
            for r in risks
            if (r["layout"], r["mask"], r["report"], r["model"]) == (layout, mask, report, model)
        ]
        check([r["truth"] for r in rows] == [0, 1], "Need both truths")
        avg.append(
            dict(
                layout=layout,
                mask=mask,
                report=report,
                model=model,
                **{k: 0.5 * sum(r[k] for r in rows) for k in ("estimate", "lo", "hi")},
            )
        )
    reach = []
    for layout, truth, model in product(SEEDS, TRUTHS, MODELS):

        def extra(report):
            (r,) = (
                q
                for q in paired
                if q["layout"] == layout
                and q["truth"] == truth
                and q["axis"] == "extent"
                and q["first"] == f"uncensored/{report}/{model}"
            )
            return r

        # A positive effect means a greater reduction from the two outer rings
        # under exact reporting. Both terms are all-minus-inner error.
        reach.append(
            dict(layout=layout, truth=truth, model=model, **difference(extra("floor"), extra("exact")))
        )
    return dict(risks=risks, contrasts=paired, averages=avg, reach=reach)
