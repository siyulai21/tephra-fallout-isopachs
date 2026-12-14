"""Retain a complete LP trace and refine off-grid violations before rescaling.

The first complete-ring calculation is fixed and does not use this extension.
The original optimizer, row scaling, grid and numerical tolerances are reused.
"""

import numpy as np

from . import calibration_minimax_solver as original
from .calibration_ring_checks import signed_check
from .calibration_tangent import check, read_number


def number(x):
    check(np.isfinite(x), "Nonfinite LP value")
    return format(x, ".17g")


def rate(survey, value):
    if value == float(survey.start):
        return str(survey.start)
    if value == float(survey.end):
        return str(survey.end)
    text = number(value)
    check(survey.start <= read_number(text) <= survey.end, "Off-support extremum")
    return text


def terms(x, z, t):
    return dict(x=list(map(number, x)), z=list(map(number, z)), t=number(t))


def sparse(weights):
    return [[int(i), number(weights[i])] for i in np.flatnonzero(weights)]


def advance(survey, grid, log, proposal):
    """Return the enlarged grid, retaining the raw proposal even if rescaling fails."""
    log.update(rates=[rate(survey, b) for b in grid])
    if proposal is None:
        return grid, None
    large, small, _, _, x, z, t = proposal
    log.update(smaller=sparse(small), larger=sparse(large), raw=terms(x, z, t))
    first, second = original.minima(survey, grid, x, z)
    g, b = min(first)
    h = -min(second)[0]
    tol = original.SETTINGS["relative_refinement"]
    inserted = [r for value, r in first if value < 1.-tol]
    inserted += [r for value, r in second if -value > t*(1.+tol)]
    refined = np.unique(np.r_[grid, inserted])
    log.update(min_g=g, max_h=h,
               minima_g=[[number(v), rate(survey, r)] for v, r in first],
               maxima_h=[[number(-v), rate(survey, r)] for v, r in second],
               added=[rate(survey, v) for v in np.setdiff1d(refined, grid)])
    if g <= 0. or h <= 0.:
        log.update(rejected="nonpositive")
        if g <= 0.:
            adverse = rate(survey, b)
            value = signed_check(survey, log["raw"], adverse)
            log.update(adverse=adverse, majorant_slack_upper=str(value))
        return refined, None
    scale = (1.+original.SETTINGS["relative_padding"])/g
    ceiling = max(float(survey.rho), h*scale*(1.+original.SETTINGS["relative_padding"]))
    return refined, terms(x*scale, z*scale, ceiling)


def search(survey):
    grid = original.rate_grid(survey, original.SETTINGS["initial_intervals"])
    events = []
    record = dict(history=events)
    for _ in range(original.SETTINGS["rounds"]):
        try:
            log, raw = original.optimize(survey, grid)
            events.append(log)
            if raw is not None:
                try:
                    laws = original.examples(survey, (grid, *raw))
                    log["common_volume_fraction"] = laws["common_volume_fraction"]
                    record["examples"] = laws
                    record["primal_round"] = len(events)
                except (ValueError, ArithmeticError) as exc:
                    log["example_error"] = str(exc)
            updated, estimator = advance(survey, grid, log, raw)
            if estimator is not None:
                record["estimator"] = estimator
                record["dual_round"] = len(events)
            if raw is None or len(updated) == len(grid):
                record["stop"] = "optimizer failure" if raw is None else "no additional rates"
                break
            grid = updated
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            record["stop"] = f"{type(exc).__name__} in search"
            record["search_error"] = str(exc)
            break
    else:
        record["stop"] = "round limit"
    return record
