"""Bound cross-covariance replacement and transfer fixed probes to the stored geometry."""
from math import e, isfinite, log1p, pi, sqrt

import numpy as np
import pandas as pd

from .calibration_geometry_bounds import EPSILON, MINIMUM
from .calibration_marginal_compare import TOL, agreement, comparisons, summaries
from .calibration_marginal_sites import CUTS, ROLES, SHAPE
from .calibration_receipts import require


def allowance(n, basis, radius, state):
    require(n > 0 and n == int(n) and 0 <= state <= 1 and 0 <= basis < float("inf"),
            "Invalid basis change, row count or state limit")
    scale = sqrt(n/MINIMUM)*basis
    floor = 1./(1./16.+n/MINIMUM)
    absolute = 49.*scale*(2.+scale)
    relative = 5.*scale/sqrt(floor)
    relative *= 2.+relative
    require(absolute < floor, "No positive lower bound for the mixed variance")
    first = second = 0.
    if basis:
        require(isfinite(radius) and radius > 0., "Invalid good-set radius")
        constant = .5/sqrt(2.*pi*e)
        first = (EPSILON+7.*scale*radius/sqrt(2.*pi*(floor-absolute))
                 - constant*log1p(-absolute/floor))
        second = (EPSILON+5.*scale*radius/sqrt(2.*pi*floor*(1.-relative))
                  - constant*log1p(-relative)) if relative < 1. else None
    cross = first if second is None else min(first, second)
    return dict(rows=n, basis=basis, norm_radius=radius, state_tv=state, correct_floor=floor,
                cross_scale=scale, absolute_variance=absolute, relative_variance=relative, coarse=first,
                sharp=second, cross=cross, allowance=min(1., state+cross))


def limits(left, right, packet, width):
    """Retain the raw geometry calculation and an explicit two-CDF rounding sensitivity."""
    require(0. <= width <= 1. and left <= right and TOL == 1.e-10, "Changed range or tolerance")
    lo, hi = left-width, right+width
    empty = lo > 1. or hi < 0.
    invalid = not 0. <= packet <= 1.
    a, b = (-1., 1.) if empty or invalid else (max(0., lo)-packet, min(1., hi)-packet)
    minimum, maximum = max(0., a, -b), max(abs(a), abs(b))
    p_low, p_high = max(0., lo-TOL), min(1., hi+TOL)
    q_low, q_high = max(0., packet-TOL), min(1., packet+TOL)
    require(p_low <= p_high and q_low <= q_high, "Empty probability range at rounding tolerance")
    signed_lo, signed_hi = p_low-q_high, p_high-q_low
    return dict(geometry_left=lo, geometry_right=hi, empty=empty, invalid_packet=invalid,
                geometry_lo=a, geometry_hi=b, geometry_sign=agreement(a, b, 0.),
                geometry_vs_001=agreement(minimum, maximum, .01),
                geometry_vs_0025=agreement(minimum, maximum, .025),
                full_lower=p_low, full_upper=p_high, packet_lower=q_low, packet_upper=q_high,
                lower=signed_lo, upper=signed_hi, sign=agreement(signed_lo, signed_hi, 0.))


def adjust(out, raw_packet, left, right, width):
    out.update(limits(left, right, raw_packet, width))
    lo, hi = out["lower"], out["upper"]
    a, b = max(0., lo, -hi), max(abs(lo), abs(hi))
    require(a-1.e-14 <= out["absolute"] <= b+1.e-14, "Centre outside adjusted limits")
    out.update(absolute_lower=a, absolute_upper=b, vs_001=agreement(a, b, .01),
               vs_0025=agreement(a, b, .025))


def apply(data, geometry):
    """Re-evaluate only decisions and limits. Original estimates stay explicit."""
    bounds, cdfs, central = [], [], []
    old = data["thresholds"]
    for row in geometry.itertuples():
        interval = allowance(row.rows, row.basis, row.norm_radius, row.state_tv)
        base = dict(survey=row.survey, bounded=bool(row.bounded))
        bounds.append(dict(**base, **interval))
        sub = old.loc[old.survey == row.survey]
        require(sub.role.tolist() == np.repeat(ROLES, len(CUTS)).tolist() and
                sub.threshold.tolist() == list(CUTS)*len(ROLES)
                and np.all(sub.bounded == base["bounded"]), "Changed threshold order")

        def shaped(key):
            return sub[key].to_numpy().reshape(SHAPE)

        w = interval["allowance"]
        updated = (np.clip(shaped("full"), 0., 1.), np.maximum(0., shaped("full_lower")-w-TOL),
                   np.minimum(1., shaped("full_upper")+w+TOL))
        fields = {"packet": np.clip(shaped("packet"), 0., 1.), "cuts": shaped("log_threshold_cm")}
        levels, coverage = comparisons(base, fields, updated)
        for record, raw in zip(levels, sub.itertuples(), strict=True):
            adjust(record, raw.packet, raw.full_lower, raw.full_upper, w)
        cdfs.extend(levels)
        central.extend(coverage)

    amended = {"allowances": pd.DataFrame(bounds), "thresholds": pd.DataFrame(cdfs),
               "intervals": pd.DataFrame(central)}
    amended["summary"], amended["contrasts"] = summaries(amended["thresholds"])
    for key, columns in (("thresholds", ["sign", "vs_001", "vs_0025"]),
                         ("intervals", ["vs_nominal"]), ("contrasts", ["sign"])):
        before, after = data[key], amended[key]
        require(np.array_equal(before["role"], after["role"])
                and np.array_equal(before["bounded"], after["bounded"]), "Changed comparison roles")
        for column in columns:
            require(np.all((after[column] == "open") | (before[column] == after[column])),
                    "Widening created a new decision")
            after["before_"+column] = before[column]
        require((after.lower <= before.lower+1.e-15).all() and (after.upper >= before.upper-1.e-15).all(),
                "Widening narrowed an interval")
    for key in ("thresholds", "intervals"):
        amended[key] = amended[key].rename(columns={"full": "mixed_centre", "packet": "packet_centre"})
    return amended
