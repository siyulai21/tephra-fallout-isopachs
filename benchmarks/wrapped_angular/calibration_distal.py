"""Tail imbalance and geometric support for the 29 historical geographic surveys."""

from itertools import groupby
from math import exp, isfinite, log

KINDS = ("measurement", "minimum", "upper", "interval")
POPULATIONS = {
    **{kind: (kind,) for kind in KINDS},
    "points": KINDS[:2],
    "all": KINDS,
}
ARC = 22.5
TOLERANCE = 1.e-9


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def endpoint(kind, q, score, median, value):
    """Bound possible bed CDFs. Point scores are log densities, never event masses."""
    require(kind in KINDS and 0. <= q <= 1. and isfinite(score), "Unknown report or invalid prediction")
    require(0. < median < float("inf") and 0. < value < float("inf"), "Nonpositive reported value or median")
    lower, upper = q, q
    mass, underflow, overshoot = None, False, 0.
    if kind == "minimum":
        upper = 1.
    elif kind in ("interval", "upper"):
        require(score <= TOLERANCE, "Event probability exceeds one")
        mass = exp(score)
        underflow = mass == 0.
        if kind == "upper":
            require(abs(q-mass) <= TOLERANCE, "Upper-limit score differs from CDF")
            lower = 0.
            overshoot = max(mass-1., 0.)
        else:
            overshoot = max(q+mass-1., 0.)
            require(overshoot <= TOLERANCE, "Interval probabilities exceed one")
            upper = min(1., q+mass)
    ratio = log(median)-log(value) if kind in KINDS[:2] else None
    return dict(cdf=q, cdf_lower=lower, cdf_upper=upper, event_mass=mass, underflow=int(underflow),
                overshoot=overshoot, log_ratio_at_report=ratio)


def tail(p):
    """Order lower to upper. Exact boundary ties remain covered."""
    require(0. <= p <= 1., "Invalid CDF")
    return int(p > .975)-int(p < .025)


def row_score(row, margin=0.):
    """The components are separate extrema, allowing different readings for each extremum."""
    require(0. <= margin <= 1., "Invalid probability margin")
    a = tail(max(0., row["cdf_lower"]-margin))
    b = tail(min(1., row["cdf_upper"]+margin))
    require(a <= b, "Invalid endpoint order")
    return (int(a == 1), int(b == 1), int(b == -1), int(a == -1), a, b)


def bearing_support(training, radius, bearing, maximum):
    """Training is a sequence of (radius, initial bearing or None, is measurement)."""
    require(maximum > 0. and radius >= 0., "Undefined training radius")
    if radius == 0. or bearing is None:
        return dict(angular_support=None, measured_support=None)
    covered = [measured for distance, angle, measured in training
               if angle is not None and distance >= .5*maximum and abs((bearing-angle+180.) % 360.-180.) <= ARC]
    return dict(angular_support=int(bool(covered)), measured_support=int(any(covered)))


def radial_class(radius, maximum):
    require(maximum > 0. and radius >= 0., "Undefined training radius")
    if radius > 1.25*maximum:
        return "far"
    if radius > maximum:
        return "near"
    return "rim" if radius > .8*maximum else "inner"


def broad_groups(named, links):
    """Unite whole named series and shared positions before outcome restriction."""
    broad = named.copy()
    for source, members in groupby(sorted(links), key=lambda item: item[0]):
        labels = {broad[name] for _, name in members}
        require(labels, f"Empty site group {source}")
        for name, key in broad.items():
            if key in labels:
                broad[name] = min(labels)
    return broad
