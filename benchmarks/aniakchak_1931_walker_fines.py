"""Sample and profile mass balance for the registered T1 Walker audit."""
from collections import defaultdict
from contextlib import nullcontext
import csv
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import log

EPS = 1e-8
F_PCT = 34.
# Component depths without a matching Appendix B distribution, in cm.
# AC-01 is a separate ambiguous case. The single identifier spans 86 cm.
ABSENT = {"31": 3.5, "39": 1.2, "42": .9, "65": 1., "56": 10.}
PROXIES = ("thickness", "equal", "grams")
MODES = ("represented", "plus-partials", "plus-56B")


def match(value):
    return int(abs(value-F_PCT) <= .5 + EPS)


@dataclass(frozen=True)
class Reading:
    label: str
    site: str
    lo: float
    hi: float
    grams: float
    passing: float


@dataclass(frozen=True)
class Point:
    site: str
    key: str
    depth: float
    # Direct grams-derived F. Weighting bases in PROXIES, then mass limits.
    values: tuple

    def order(self):
        n = int(self.site) if self.site.isdigit() else 1000
        return n, self.site, self.key, self.depth


def observed(r, raw, paired):
    page = r["page"]
    t = raw[page]
    if t["id"] != r["field_id"].replace("ANI-0", "ANI-"):
        raise ValueError(f"Review field label on p. {page}")
    g = [Fraction(t[f"g{i}"]) for i in range(20)]
    if sum(g) != Fraction(t["total"]):
        raise ValueError(f"Review printed mass on p. {page}")
    f = float(100 * sum(g[11:]) / sum(g))
    if abs(f - float(paired[page]["raw_F_pct"])) > 1e-8 or t["id"] != paired[page]["id"]:
        raise ValueError("Review Appendix B link")
    printed = float(t["F"].removesuffix("%"))
    complement = float(100 - Fraction(t["c10"]))
    low, *rest = map(float, r["context_cm"].split("-"))
    high = rest[0] if rest else low
    record = Reading(t["id"], r["site"], low, high, float(sum(g)), f)
    out = dict(site=r["site"], id=t["id"], appendix_A=r["appendix_A"], appendix_B=page,
               layer=r["layer"], layer_cm=r["context_cm"], field_status=r["status"],
               grams=t["total"], passing_g=f"{float(sum(g[11:])):.3f}",
               direct_pct=f, printed_pct=printed, complement_pct=complement,
               direct_round=match(f), printed_round=match(printed),
               complement_round=match(complement))
    return record, out


def avg(xs, w):
    return sum(a*b for a, b in zip(xs, w, strict=True))/sum(w)


def aggregate(group, extra, depth):
    """At most one layer depth varies in each inspected T1 profile."""
    obs = [item.passing for item in group]
    free = [item for item in group if item.hi != item.lo]
    widths = [item.lo for item in group]
    delta = depth - extra - sum(widths)
    if free:
        (item,) = free
        widths[group.index(item)] += delta
        if not -EPS <= delta <= item.hi-item.lo+EPS:
            raise ValueError("Representative thickness outside the field range")
    elif abs(delta) > EPS:
        raise ValueError("Unresolved thickness budget")
    thickness = avg(obs, widths)
    equal = avg(obs, [1.]*len(obs))
    grams = avg(obs, [item.grams for item in group])
    return thickness, equal, grams, min(obs), max(obs)


def profiles(beds, appendix, raw, paired):
    labels, reports = [], []
    points = {kind: {method: [] for method in ("limits", "map")} for kind in MODES}
    groups = defaultdict(list)
    optional = []
    for r in appendix:
        if r["unit"] != "T1":
            continue
        entry, out = observed(r, raw, paired)
        labels.append(out)
        if r["status"] == "linked":
            groups[entry.site].append(entry)
        elif r["status"] == "ambiguous" and entry.label == "ANI-56B":
            optional.append(entry)
        else:
            raise ValueError("Review unlinked T1 labels")
    if len(labels) != 22 or len(groups) != 15 or len(optional) != 1:
        raise ValueError("Unexpected T1 coverage")
    for site, base in groups.items():
        bed = beds[site]
        if bed["fitted_kind"] not in ("measurement", "interval"):
            raise ValueError("No complete depth")
        variants = (("56B-T2", base, 10.), ("56B-T1", base + optional, 1.)) if site == "56" else (
            ("linked", base, ABSENT.get(site, 0.)),)
        for variant, group, extra in variants:
            low, high, mapped = [float(bed[k]) for k in ("lower_cm", "upper_cm", "map_statistic_cm")]
            depths = (("limits", sorted({low, high})), ("map", [mapped]))
            status = "partial" if extra else ("span-uncertain" if site == "AC-01" else "represented")
            for method, values in depths:
                for depth in values:
                    result = aggregate(group, extra, depth)
                    t, equal, grams, a, b = result
                    low_f = (1.-extra/depth)*t
                    high_f = low_f + 100.*extra/depth
                    unknown = status != "represented"
                    reports.append(dict(site=site, variant=variant, coverage=status,
                                        source=method, site_cm=depth, unknown_cm=extra,
                                        labels=" ".join(v.label for v in group),
                                        observed_min=a, observed_max=b, equal_pct=equal,
                                        gram_pct=grams, observed_depth_pct=t,
                                        depth_lower_pct=low_f, depth_upper_pct=high_f,
                                        all_mass_inf_pct=0. if unknown else a,
                                        all_mass_sup_pct=100. if unknown else b))
                    for mode in MODES:
                        if status == "represented":
                            points[mode][method].append(Point(site, site, depth, result))
                        elif mode != "represented" and (site != "56"
                                                       or (mode == "plus-56B") == (variant == "56B-T1")):
                            for v in group:
                                points[mode][method].append(Point(site, v.label, depth,
                                                                (v.passing,) * len(result)))
    return labels, reports, points


def interpolate(x, thin, thick):
    """All endpoints at the whole-site thickness. No extrapolation."""
    if not thin.depth < x < thick.depth or thin.site == thick.site:
        raise ValueError("Need two distinct bracketing sites")
    z = (x-thin.depth)/(thick.depth-thin.depth)
    q = log(x/thin.depth)/log(thick.depth/thin.depth)
    names = (*PROXIES, "inf", "sup")
    return {method+"_"+k: a+(b-a)*w for method, w in (("lin", z), ("log", q))
            for k, a, b in zip(names, thin.values, thick.values, strict=True)}


def brackets(points, target):
    pairs = [(lo, hi) for lo, hi in product(points, repeat=2)
             if lo.site != hi.site and lo.depth < target-EPS and hi.depth > target+EPS]
    return sorted(pairs, key=lambda p: (round(p[1].depth-p[0].depth, 9),
                                        p[0].order(), p[1].order()))


def mark(point):
    return f"{point.key}@{point.depth:g}"


def summary(group, points, target, stream):
    pairs = brackets(points, target)
    scores = []
    for i, (lo, hi) in enumerate(pairs, 1):
        out = interpolate(target, lo, hi)
        scores.append(out)
        if stream is not None:
            item = dict(**group, rank=i, thin=mark(lo), thick=mark(hi),
                        **{k: f"{s:.7f}" for k, s in out.items()})
            if not stream.tell():
                csv.DictWriter(stream, item, lineterminator="\n").writeheader()
            csv.DictWriter(stream, item, lineterminator="\n").writerow(item)
    result = dict(**group, pairs=len(scores),
                  nearest_thin=mark(pairs[0][0]) if pairs else "",
                  nearest_thick=mark(pairs[0][1]) if pairs else "")
    for method in ("lin", "log"):
        k = method+"_thickness"
        result[method+"_nearest"] = scores[0][k] if pairs else ""
        result[method+"_min"] = min((v[k] for v in scores), default="")
        result[method+"_max"] = max((v[k] for v in scores), default="")
        result[method+"_hits"] = sum(match(v[k]) for v in scores)
        result[method+"_other_proxy_hits"] = sum(
            any(match(v[method+"_"+j]) for j in PROXIES[1:]) for v in scores)
        result[method+"_span_hits"] = sum(
            v[method+"_inf"] <= F_PCT+.5+EPS and v[method+"_sup"] >= F_PCT-.5-EPS
            for v in scores)
    return result


def compare(refs, windows, points, details):
    """Share identical angle masks. Keep all source tags on repeated targets."""
    pools = {}
    cases = []
    target_set = defaultdict(list)
    for tag, ref in refs.items():
        target_set[ref/10].append(tag)
    with (details.open("x", newline="", encoding="utf-8") if details else nullcontext()) as stream:
        for window in windows:
            eligible = set(window["sites"].split())
            for mode, choices in points.items():
                keys = tuple(sorted({v.key for v in choices["map"] if v.site in eligible}))
                if keys not in pools:
                    name = f"G{len(pools)+1}"
                    pools[keys] = name
                    for method, members in choices.items():
                        values = [v for v in members if v.site in eligible]
                        for x, tags in target_set.items():
                            ID = dict(pool=name, source=method, refs=" ".join(tags),
                                      target_cm=f"{x:.6f}")
                            cases.append(summary(ID, values, x, stream))
                window[mode] = pools[keys]
    return [dict(pool=name, keys=" ".join(ids)) for ids, name in pools.items()], cases
