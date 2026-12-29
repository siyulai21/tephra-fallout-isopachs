"""Evidence tiers and anchored terminal exponential for all SPS fields."""

import numpy as np

from .area_laws import exponential_integral


TERMINAL = "terminal exponential"
# Minimum hull fraction, distinct stations on each side, consecutive ranks.
TIERS = {
    "quarter-perimeter": (.25, 3, 5),
    "limited-perimeter": (.10, 2, 5),
    "sparse-brackets": (0., 1, 5),
    "short-brackets": (0., 1, 3),
}


def terminal_band(table):
    """Take the outermost connected band in the first usable evidence tier."""
    resolved = ((table.area_refinement <= .05) & (table.area_km2 > 0)
                & ~table.reaches_earth_rim & np.isfinite(table.area_km2))
    for name, (coverage, sites, count) in TIERS.items():
        keep = (resolved & (table.perimeter_in_hull >= coverage)
                & (table.thicker_sites >= sites) & (table.thinner_sites >= sites))
        ix = np.flatnonzero(keep)
        breaks = ((np.diff(table["rank"].to_numpy()[ix]) != 1)
                  | (np.diff(table.area_km2.to_numpy()[ix]) >= 0))
        for run in np.split(ix, np.flatnonzero(breaks) + 1):
            if len(run) >= count:
                return name, run
    return None, np.array([], dtype=int)


def sps_band(table):
    """Extend a screened SPS field toward thinner, continuously bracketed levels.

    A small hull fraction alone cannot start a new band. Require unambiguous
    bounds at three distinct locations on either side of each added level.
    Apply to surveys, individual phases and residuals. Sparse fallbacks stay put.
    """
    screen, ix = terminal_band(table)
    if screen not in ("quarter-perimeter", "limited-perimeter") or ix[0] == 0:
        return screen, ix
    first = ix[0]
    while first > 0:
        outer, inner = table.iloc[first - 1], table.iloc[first]
        if not (outer["rank"] + 1 == inner["rank"]
                and np.isfinite(outer.area_km2) and outer.area_km2 > inner.area_km2
                and not outer.reaches_earth_rim and outer.area_refinement <= .05
                and outer.perimeter_in_hull >= .05 and outer.thicker_sites >= 3
                and outer.bounded_thinner_sites >= 3):
            break
        first -= 1
    if first == ix[0]:
        return screen, ix
    return "extended-perimeter", np.arange(first, ix[-1] + 1)


def _continue(band, stop):
    outer = band.iloc[0]
    x, t = float(outer.sqrt_area_km), float(outer.thickness_cm)
    dx = x - band.sqrt_area_km.to_numpy()
    y = np.log(band.thickness_cm.to_numpy() / t)
    if len(dx) < 2 or not 0 < x < stop or not np.all(np.diff(dx) > 0):
        raise ValueError("Expected nested areas inside the Earth domain")
    rate = float((dx @ y) / (dx @ dx))
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("A terminal exponential must thin outwards")
    tail = exponential_integral(np.log(t), x, stop, rate)
    return dict(rate_per_km=rate, distal_km3=float(tail), volume_km3=float(outer.enclosed_km3 + tail),
                ranks=len(band), inner_cm=float(band.thickness_cm.iloc[-1]),
                rank_fit_rmse_log_cm=float(np.sqrt(np.mean((y-rate*dx)**2))))


def terminal_estimate(table, stop):
    """Keep complete mapped columns inside the anchor. Replace only the outside."""
    return _estimate(table, stop, *sps_band(table))


def _estimate(table, stop, screen, ix):
    if not len(ix):
        return None
    outer = table.iloc[ix[0]]
    # Quarter-octave ranks, including the anchor. Never bridge missing levels.
    primary = _continue(table.iloc[ix[:9]], stop)
    return dict(method=TERMINAL, screen=screen, **primary,
                one_octave_km3=_continue(table.iloc[ix[:5]], stop)["volume_km3"],
                outer_cm=float(outer.thickness_cm), outer_sqrt_area_km=float(outer.sqrt_area_km),
                mapped_core_km3=float(outer.enclosed_km3), bracketed_ranks=len(ix),
                thicker_sites=int(outer.thicker_sites),
                thinner_sites=int(outer.bounded_thinner_sites if screen == "extended-perimeter"
                                  else outer.thinner_sites),
                perimeter_in_hull=float(outer.perimeter_in_hull))


SEGMENTED = "anchored segmented exponential"
# Two octaves per exponential segment. Area scales as the square of
# length, so the asymptotic mass ratio between segments is 2/4 = 1/2.
STEP = np.log(4.)
GROWTH = np.sqrt(2.)


def segmented_drop(distance):
    """Continuous log drop as a function of distance in initial e-fold lengths."""
    i = np.floor(np.log1p((GROWTH - 1.) * distance / STEP) / np.log(GROWTH))
    stretch = GROWTH**i
    left = STEP * (stretch - 1.) / (GROWTH - 1.)
    return i * STEP + (distance - left) / stretch


def profile_drop(estimate, distance):
    """Evaluate an explicit segmented curve or the regular two-octave law."""
    if "profile" in estimate:
        x, drop = estimate["profile"]
        return np.interp(distance, x, drop)
    return segmented_drop(estimate["rate_per_km"] * distance)


def segmented_tail(estimate, stop):
    """Use exactly the same breakpoints as profile_drop for the volume."""
    x = estimate["outer_sqrt_area_km"]
    log_t = np.log(estimate["outer_cm"])
    rate = estimate["rate_per_km"]
    tail = 0.
    if "profile" in estimate:
        distances, drops = estimate["profile"]
        if not np.isclose(x + distances[-1], stop, rtol=1.e-10):
            raise ValueError("Explicit profile belongs to a different Earth domain")
        rates = np.diff(drops) / np.diff(distances)
        for j, k in enumerate(rates):
            tail += exponential_integral(log_t - drops[j], x + distances[j], x + distances[j+1], k)
        return dict(estimate, segmented=True, method=SEGMENTED, distal_km3=tail,
                    volume_km3=estimate["mapped_core_km3"] + tail)
    while x < stop:
        end = min(x + STEP / rate, stop)
        if end <= x:
            raise ArithmeticError("Unresolved exponential segment")
        tail += exponential_integral(log_t, x, end, rate)
        x, log_t, rate = end, log_t - STEP, rate / GROWTH
    return dict(estimate, segmented=True, method=SEGMENTED, distal_km3=tail,
                volume_km3=estimate["mapped_core_km3"] + tail)


def segmented_estimate(table, stop):
    """Use the same observed anchor and initial slope for both SPS products."""
    single = terminal_estimate(table, stop)
    if single is None:
        return None
    return segmented_tail(single, stop)
