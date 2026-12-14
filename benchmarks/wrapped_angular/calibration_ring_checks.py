"""Shared standard-library replay of complete-ring search controls."""

from .calibration_tangent import Slack, check, read_number


def signed_check(survey, raw, site):
    """Check the unscaled majorant at the adverse point by outward arithmetic."""
    weights = tuple((r, read_number(a)-survey.rho*read_number(b))
                    for r, a, b in zip(survey.radii, raw["x"], raw["z"], strict=True))
    point = read_number(site)
    check(survey.start <= point <= survey.end, "Adverse point outside rate interval")
    return Slack(-1, weights).upper_at(point)


def history(survey, record):
    """Check rate nesting and direct negative slack witnesses, without running an LP."""
    events = record["history"]
    check(len(events) <= 40, "Excess proposal rounds")
    expected = None
    faults = []
    for i, event in enumerate(events, 1):
        if "rates" not in event:
            check(i == len(events) and record.get("search_error"), "Unreported interrupted LP")
            continue
        points = list(map(read_number, event["rates"]))
        check(points == sorted(set(points)) and len(points) >= 257 and
              points[0] == survey.start and points[-1] == survey.end, "Unexpected search grid")
        if expected is not None:
            check(expected == points, "Different rate insertions")
        if event["status"] != 0:
            check(i == len(events) and "raw" not in event, "Failed solver outcome used")
            continue
        for name in ("larger", "smaller"):
            atoms = event[name]
            check(all(type(j) is int and 0 <= j < len(points) and read_number(mass) > 0
                      for j, mass in atoms), "Invalid primal proposal")
        if "added" not in event:
            check(i == len(events) and record.get("search_error"), "Incomplete LP details")
            continue
        new = list(map(read_number, event["added"]))
        check(new == sorted(set(new)-set(points)) and
              all(survey.start < r < survey.end for r in new), "Invalid new search points")
        expected = sorted(points+new)
        adverse = event.get("adverse")
        if event["min_g"] <= 0 or event["max_h"] <= 0:
            check(event.get("rejected") == "nonpositive", "Unusable dual was rescaled")
            check((adverse is not None) == (event["min_g"] <= 0), "Missing adverse point")
        if adverse is not None:
            upper = signed_check(survey, event["raw"], adverse)
            check(str(upper) == event["majorant_slack_upper"], "Changed adverse bound")
            faults.append(dict(round=i, adverse=adverse, negative=upper < 0,
                               majorant_slack_upper=str(upper)))
    if "estimator" in record:
        step = record["dual_round"]
        check(1 <= step <= len(events) and "rejected" not in events[step-1]
              and events[step-1]["status"] == 0, "Invalid dual round")
    if "examples" in record:
        step = record["primal_round"]
        check(1 <= step <= len(events) and "example_error" not in events[step-1]
              and events[step-1]["status"] == 0, "Invalid primal round")
    return faults
