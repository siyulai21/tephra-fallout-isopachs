"""Compare the printed grain distributions to the displayed masses.

Use rational arithmetic in grams and fractions. Convert to percentage
points only at the display and reporting boundaries. Rounding enclosures
are marginal feasibility checks. Nothing here infers a field correction.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import accumulate
from math import ceil, floor

from .aniakchak_1931_sieve_sources import MASS, CUM

EPS = Q(1, 10**10)  # numerical tolerance in the unit being compared
HALF = Q(1, 200)     # percent or phi
G = Q(1, 2000)       # grams
PCT = HALF / 100
RULES = ("raw_S", "raw_W", "squared_S", "squared_W", "expanded_S", "expanded_W", "retained")
CUTS = (10, 11, 12)  # first included index, respectively 0, 0.5 and 1 phi


def hit(value, printed, allowance=HALF):
    """Both arguments in stated units. None means unscored."""
    if value is None:
        return None
    return abs(value-printed) <= allowance + EPS


def shared(a, b):
    """Could two predictions print as the same hundredth?"""
    if a is None or b is None:
        return None
    return ceil((max(a, b)-HALF-EPS)*100) <= floor((min(a, b)+HALF+EPS)*100)


def share(a, b):
    """Mass fraction of a in two disjoint sets."""
    return a/(a+b) if a+b > 0 else None


def box(x, error=G):
    return max(Q(), x-error), x+error


def total_box(values):
    return tuple(sum(xs, Q()) for xs in zip(*(box(x) for x in values))) if values else (Q(), Q())


def contains(bounds, target, allowance=HALF):
    if bounds is None:
        return None
    low, high = bounds
    return low-allowance-EPS <= target <= high+allowance+EPS


def percent(x):
    return None if x is None else 100*x


def percentages(pair):
    return None if pair is None else tuple(100*x for x in pair)


@dataclass(frozen=True)
class Sample:
    page: int
    label: str
    masses: tuple
    weight: Q
    pan: Q
    printed: tuple
    F: Q
    quantiles: tuple
    sigma: Q

    @classmethod
    def from_row(cls, r):
        return cls(
            int(r["page"]), r["id"], tuple(Q(r[g]) for g in MASS), Q(r["total"]),
            Q(r["bulk_pan"])/100, tuple(Q(r[c])/100 for c in CUM),
            Q(r["F"].removesuffix("%"))/100,
            tuple(Q(r[k]) for k in ("phi5", "phi16", "md", "phi84", "phi95")),
            Q(r["sigma"]),
        )

    @property
    def P(self):
        return self.masses[-1]

    @property
    def C(self):
        return sum(self.masses[:-1], Q())

    @property
    def S(self):
        return self.C+self.P


def distribution(s, rule):
    """Predicted masses as fractions. Keep conflicting denominators visible."""
    if rule not in RULES:
        raise ValueError(rule)
    c, p = s.C, s.P
    if rule == "retained":
        return tuple(g/c for g in s.masses[:-1]) + (Q(),) if c else None
    form, base = rule.split("_")
    d = s.S if base == "S" else s.weight
    if not d:
        return None
    q = p/d
    if form == "raw":
        return tuple(g/d for g in s.masses)
    if form == "squared":
        if not c:  # no retained class over which to allocate the remainder
            return None
        weight = (1-q*q)/c
    else:
        weight = (1+q)/d
    return tuple(g*weight for g in s.masses[:-1]) + (q*q,)


def cumulative(s, rule):
    if rule == "printed":
        return s.printed
    dist = distribution(s, rule)
    return tuple(accumulate(dist)) if dist is not None else None


def passing(dist, first):
    return None if dist is None else sum(dist[first:], Q())


def tail_bounds(s, rule, first):
    """Enclose a tail, from 'first' through the pan, in fractions.

    a = retained mass in the tail, b = retained mass outside. With S as
    denominator, squared and expanded equal 1-b*(a+b+2P)/(a+b+P)**2.
    This increases with a and P and decreases with b. Keep those shared
    quantities together when taking endpoint combinations.
    """
    if rule not in RULES or not 1 <= first <= 19:
        raise ValueError((rule, first))
    a0, a1 = total_box(s.masses[first:-1])
    b0, b1 = total_box(s.masses[:first])
    p0, p1 = box(s.P)
    w0, w1 = box(s.weight)
    if rule == "retained":
        return (share(a0, b1), share(a1, b0)) if a0+b0 else None
    name, base = rule.split("_")
    if base == "S" and not a0+b0+p0:
        return None
    if base == "W" and not w0:
        return None
    if name == "squared" and (not a0+b0 or (base == "W" and p1 > w0)):
        return None

    def value(a, b, p, w):
        d = a+b+p if base == "S" else w
        if name == "raw":
            return (a+p)/d
        q = p/d
        if name == "expanded":
            return q*q + a*(1+q)/d
        return q*q + share(a, b)*(1-q*q)

    return value(a0, b1, p0, w1), value(a1, b0, p1, w0)


def mass_balance(s):
    low, high = total_box(s.masses)
    w0, w1 = box(s.weight)
    return dict(
        S_g=s.S, W_g=s.weight, W_minus_S_g=s.weight-s.S, match=hit(s.S, s.weight, G),
        balance_low_g=w0-high, balance_high_g=w1-low, interval=contains((low, high), s.weight, G),
    )


def implied(s):
    """Effects required if the printed percentage described a dry mass.

    Blank bounds in the fine-fixed branch with p = 0 have no finite
    upper end when P is positive. Current pages all have P,C > 0.
    """
    p, P, C, W = s.pan, s.P, s.C, s.weight
    p0, p1 = max(Q(), p-PCT), min(Q(1), p+PCT)
    c0, c1 = total_box(s.masses[:-1])
    x0, x1 = box(P)
    w0, w1 = box(W)
    if not (C > 0 and P > 0 and p1 < 1 and x0 > 0 and c0 > 0):
        return None
    fine, f0, f1 = C*p/(1-p), c0*p0/(1-p0), c1*p1/(1-p1)
    a, a0, a1 = fine/P, f0/x1, f1/x0
    coarse = P*(1-p)/p if p else None
    low = x0/p1
    high = x1/p0 if p0 else None
    tol = EPS  # grams
    return dict(
        relative=fine/P, relative_low=a0, relative_high=a1, allows_inverse_fine=a1+EPS >= 1,
        hypothetical_wet_pct=100*(1-a), wet_low_pct=100*(1-a1), wet_high_pct=100*(1-a0),
        fine_if_C_g=fine, total_if_C_g=C+fine, fixed_C_minus_W_g=C+fine-W,
        total_if_C_low_g=c0+f0, total_if_C_high_g=c1+f1,
        fixed_C_allows_W=c0+f0 <= w1+tol and c1+f1 >= w0-tol,
        subtract_g=P-fine, subtract_low_g=x0-f1, subtract_high_g=x1-f0,
        coarse_if_P_g=coarse, total_if_P_g=P/p if p else None,
        fixed_P_minus_W_g=P/p-W if p else None, total_if_P_low_g=low, total_if_P_high_g=high,
        total_if_P_unbounded=high is None,
        fixed_P_allows_W=low <= w1+tol and (high is None or high >= w0-tol),
    )


def pan_boundary(s):
    """Compare including the next coarser class in an alternative pan."""
    together = s.masses[-1]+s.masses[-2]
    q = together/s.S if s.S else None
    result = dict(pan_plus_4_g=together, printed_percent=100*s.pan,
                  printed_tail_percent=100*(1-s.printed[-3]))
    bounds = tail_bounds(s, "raw_S", 18)
    for name, exponent in (("raw", 1), ("squared", 2)):
        value = None if q is None else 100*q**exponent
        enclosure = None if not bounds else tuple(100*x**exponent for x in bounds)
        result.update({
            name+"_pct": value,
            name+"_matches_pan": hit(value, 100*s.pan),
            name+"_pan_interval": contains(enclosure, 100*s.pan),
            name+"_matches_printed_tail": hit(value, 100*(1-s.printed[-3])),
        })
    return result


def curve_row(s, rule):
    dist = distribution(s, rule)
    direct = cumulative(s, "raw_S")
    squared = cumulative(s, "squared_S")
    pp = tuple(percent(x) for x in s.printed)
    curve = tuple(map(percent, accumulate(dist))) if dist is not None else (None,)*20
    pan = None if dist is None else 100*dist[-1]
    bounds = percentages(tail_bounds(s, rule, 19))
    bad = [i for i, (a, b) in enumerate(zip(curve, pp)) if hit(a, b) is False]
    usable = sum(a is not None for a in curve)
    worst = max(range(20), key=lambda i: abs(curve[i]-pp[i])) if usable else None
    pan_hit = hit(pan, 100*s.pan)
    out = dict(
        rule=rule, n=usable, matches=usable-len(bad), matches_to_3_5=18-sum(i<18 for i in bad)
        if usable else 0, miss_indices=" ".join(map(str, bad)), worst_index=worst,
        signed_worst_pp=curve[worst]-pp[worst] if usable else None,
        matches_all=not bad if usable else None,
        pan_pct=pan, pan_match=pan_hit,
        pan_error_pp=pan-100*s.pan if pan is not None else None,
        pan_implied_from_c18_pct=100-pp[18],
        pan_from_c18_match=hit(pan, 100-pp[18]),
        pan_low_pct=bounds[0] if bounds else None, pan_high_pct=bounds[1] if bounds else None,
        pan_interval=contains(bounds, 100*s.pan),
        both_renderings=pan_hit and not bad,
    )
    for label, other in (("raw", direct), ("square", squared)):
        if not usable or other is None:
            out[f"shares_{label}_cells"] = out[f"shares_{label}_pan"] = None
            continue
        out[f"shares_{label}_cells"] = sum(shared(curve[i], 100*other[i]) for i in range(20))
        out[f"shares_{label}_pan"] = shared(pan, 100*(other[-1]-other[-2]))
    return out


def F_row(s, rule, first):
    """Weight passing 1 mm, plus both adjacent conventions."""
    if first not in CUTS:
        raise ValueError(first)
    direct = percent(passing(distribution(s, "raw_S"), first))
    scaled = percent(passing(distribution(s, "squared_S"), first))
    complement = 100*(1-s.printed[first-1])
    target = 100*s.F
    x = complement if rule == "printed" else percent(passing(distribution(s, rule), first))
    bounds = None if rule == "printed" else percentages(tail_bounds(s, rule, first))
    return dict(
        rule=rule, first_index=first, F_pct=x, error_pp=x-target if x is not None else None,
        match=hit(x, target), lower_pct=bounds[0] if bounds else None,
        upper_pct=bounds[1] if bounds else None, interval=contains(bounds, target),
        shares_raw=shared(x, direct), shares_square=shared(x, scaled),
        matches_complement=hit(x, complement),
    )
