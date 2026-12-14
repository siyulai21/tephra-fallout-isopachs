"""Validate proposed measures, continuum witnesses and nesting without a linear program."""

from decimal import Decimal
from itertools import permutations

from .calibration_mixture_bounds import DOWN, UP, primal, require, witness


def endpoint(kind, support, proof):
    lower, upper = ((proof["objective"], support["volume_high"]) if kind == "minimum"
                    else (support["volume_low"], proof["objective"]))
    gap = UP.subtract(Decimal(upper), Decimal(lower))
    base = Decimal(upper if kind == "minimum" else lower)
    ratio = UP.divide(gap, max(Decimal(1), base))
    require(gap >= 0, "Contradictory objective bounds")
    return dict(lower=lower, upper=upper, gap=str(gap), relative=str(ratio),
                passed=ratio <= Decimal("1e-4"))


def trace(problem, runs):
    """Re-evaluate all recorded proposals, even ones that were discarded."""
    require(1 <= len(runs) <= 2, "Unexpected objective count")
    feasible, excluded, limits = [], [], {}
    attempts, segments, depth = 0, 0, 0
    for kind, trial in zip(("minimum", "maximum")[:len(runs)], runs, strict=True):
        require(trial["direction"] == kind and 1 <= len(trial["history"]) <= 40,
                "Wrong objective or solver budget")
        decision = "unresolved"
        for j, row in enumerate(trial["history"]):
            require(decision == "unresolved" and row["round"] == j+1, "Unexpected solver attempt")
            require(row["kind"] in (kind, "exclude"), "Changed witness type")
            attempts += 1
            if row["status"] != 0:
                require("support" not in row and "proposal" not in row, "Used failed LP")
                continue
            actual = primal(problem, row["atoms"])
            require(actual == row["support"], "Changed measure check")
            if actual["feasible"]:
                feasible.append(row["atoms"])
            if "proposal" not in row:
                continue
            candidate = row["proposal"]
            result = witness(problem, row["kind"], candidate["coefficients"])
            require(candidate["check"] == result, "Changed continuum witness")
            segments += result["segments"]
            depth = max(depth, result["depth"])
            if result["status"] != "verified":
                continue
            if row["kind"] == "exclude":
                require(Decimal(result["objective"]) > 0, "Nonpositive separating value")
                excluded.append(result)
                decision = "excluded"
                continue
            require(actual["feasible"], "Missing feasible measure for volume bound")
            bracket = endpoint(kind, actual, result)
            require(row["bracket"] == bracket, "Changed accuracy gate")
            if bracket["passed"]:
                limits[kind] = bracket
                decision = "complete"
        require(decision == trial["status"], "Changed objective classification")
    require(not (excluded and feasible), "Incompatible witnesses for one set of ring limits")
    require(len(runs) == 2 or excluded, "Missing second objective")
    if excluded:
        status = "excluded"
    elif feasible:
        status = "feasible"
    else:
        status = "unresolved"
    check = dict(status=status, minimum="minimum" in limits, maximum="maximum" in limits,
                 rounds=attempts, segments=segments, depth=depth, valid_examples=len(feasible),
                 separating_margin=excluded[0]["objective"] if excluded else None)
    if "minimum" in limits:
        row = limits["minimum"]
        check.update(min_dual=row["lower"], min_example=row["upper"], min_gap=row["relative"])
    if "maximum" in limits:
        row = limits["maximum"]
        check.update(max_example=row["lower"], max_dual=row["upper"], max_gap=row["relative"])
    if len(limits) == 2:
        outer_min, inner_min, inner_max, outer_max = map(Decimal, (
            check["min_dual"], check["min_example"], check["max_example"], check["max_dual"]))
        require(outer_min <= outer_max and inner_min > 0 and inner_max > 0, "Inconsistent extrema")
        if outer_min > 0:
            lower = max(Decimal(1), DOWN.divide(inner_max, inner_min))
            upper = UP.divide(outer_max, outer_min)
            require(lower <= upper, "Invalid ratio bracket")
            check.update(ratio_lower=str(lower), ratio_upper=str(upper))
    return check, feasible


def classification(header, check):
    if header["generating_law"]:
        require(check["status"] != "excluded", "Rejected a known feasible mean")
    truth = Decimal(str(header["true_km3"]))
    for problem, field in ((check["minimum"], "min_dual"), (check["maximum"], "max_dual")):
        if problem:
            value = Decimal(check[field])
            if (truth < value if field == "min_dual" else truth > value):
                require(not header["generating_law"], "Known volume outside the checked limits")
                return "below" if field == "min_dual" else "above"
    if check["minimum"] and check["maximum"]:
        # Interpolation between two feasible measures preserves every observation interval.
        if Decimal(check["min_example"]) <= truth <= Decimal(check["max_example"]):
            return "attainable"
        return "numerically-open"
    return "unavailable"


def nested(rows):
    """Check every nested pair in the same layout, including nonadjacent ones."""
    for (i, a), (j, b) in permutations(rows.items(), 2):
        tight, detail, atoms = a
        loose, other, _ = b
        if (len(loose.radii) > len(tight.radii) or loose.tolerance < tight.tolerance
                or loose.domain[0] > tight.domain[0]):
            continue
        require(tight.radii[:len(loose.radii)] == loose.radii
                and tight.targets[:len(loose.targets)] == loose.targets, "Different common observations")
        require(not (detail["status"] == "feasible" and other["status"] == "excluded"),
                "Non-nested feasibility")
        for example in atoms:
            require(primal(loose, example)["feasible"], "Example lost under a relaxation")
        minimum = detail["minimum"] and other["minimum"]
        maximum = detail["maximum"] and other["maximum"]
        if minimum:
            require(Decimal(other["min_dual"]) <= Decimal(detail["min_example"]),
                    "Minimum increases under a relaxation")
        if maximum:
            require(Decimal(other["max_dual"]) >= Decimal(detail["max_example"]),
                    "Maximum decreases under a relaxation")
        if "ratio_upper" in other and "ratio_lower" in detail:
            require(Decimal(other["ratio_upper"]) >= Decimal(detail["ratio_lower"]),
                    "Ratio decreases under a relaxation")
        yield dict(tight=i, loose=j, examples=len(atoms), minimum=minimum, maximum=maximum)
