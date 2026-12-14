"""Reconcile fixed geographic identities, denominators and pre-existing measurement scores."""

from collections import Counter, defaultdict
from fractions import Fraction
from math import isclose, isfinite

from .calibration_distal import ARC, KINDS, endpoint, radial_class, require, tail
from .calibration_distal_inputs import LABELS, MERGE, checked, reference
from .calibration_distal_weights import collect


def network(named, broad):
    positions = collect(reference("overlap/positions.csv"), "position")
    names = defaultdict(set)
    for (i,), rows in positions.items():
        require(int(i) > 0, "Reserved position number")
        sites = {row["eruption"] for row in rows}
        for s in sites:
            names[s].update(sites-{s})
    groups = []
    for s in sorted(named):
        neighbours = sorted(names[s])
        extra = sorted(set(MERGE)-{s}) if s in MERGE else []
        require(all(broad[s] == broad[t] for t in neighbours+extra), "Broken group links")
        groups.append(dict(eruption=s, named=named[s], broad=broad[s],
                           shared_metre="|".join(neighbours), regional_link="|".join(extra)))
    return groups


def check_site(row, named, broad):
    s = row["eruption"]
    require((row["named"], row["broad"]) == (named[s], broad[s]), "Different source grouping")
    require(row["radial"] == radial_class(row["radius_km"], row["max_train_km"]), "Changed radius class")
    values = endpoint(row["kind"], row["cdf"], row["log_score"], row["bed_median_cm"], row["report_cm"])
    for k, v in values.items():
        if isinstance(v, float):
            require(isclose(v, row[k], rel_tol=1.e-13, abs_tol=1.e-15), f"Changed {k}")
        else:
            require(v == row[k], f"Different endpoint {k}")
    if row["kind"] == "interval":
        require(row["upper_cm"] > row["report_cm"], "Unordered bounds")
    else:
        require(row["upper_cm"] is None, "Spurious finite upper endpoint")
    if row["bearing_deg"] is None:
        require(all(row[k] is None for k in ("angular_support", "measured_support", "closest_deg",
                                            "nearest_measured_deg")), "Undefined bearing comparison")
        return
    require(isfinite(row["bearing_deg"]), "Invalid azimuth")
    for label, angle in (("angular_support", "closest_deg"), ("measured_support", "nearest_measured_deg")):
        distance = row[angle]
        require(distance is None or 0. <= distance <= 180., "Invalid angular span")
        require(row[label] == int(distance is not None and distance <= ARC), "Wrong angular support")
    require(row["angular_support"] >= row["measured_support"], "Inconsistent angular support")


def reconcile(sites, masks, sources):
    _, named, broad, folds, slots = sources
    by_id = checked(lambda r: (r["eruption"], r["row_id"]), sites)
    by_fold = collect(sites, "eruption", "fold")
    require(len(by_id) == 3718 and len(masks) == 116 and set(by_fold) == set(folds)
            == set(checked(lambda m: (m["eruption"], m["fold"]), masks)), "Changed geographic masks")
    for row in sites:
        check_site(row, named, broad)
    summaries = []
    for mask in masks:
        key = mask["eruption"], mask["fold"]
        first, alternate, rows = folds[key], slots[key], by_fold[key]
        require(all(mask[c] == r[c] for r in rows for c in ("max_train_km", "named", "broad")),
                f"Changed fold geometry or identity {key}")
        counts = Counter(r["kind"] for r in rows)
        beyond = [r for r in rows if r["radial"] in ("near", "far")]
        require(all(counts[kind] == mask["test_"+col] for kind, col in LABELS.items())
                and len(rows) == int(first["test"]) == mask["test"]
                and mask["train"] == int(first["train"])
                and counts["measurement"] == int(first["measured"])
                and len(beyond) == int(first["beyond"])
                and sum(r["kind"] == "measurement" for r in beyond) == int(first["measured_beyond"])
                # calibration_blocks writes the fold table at ten significant digits.
                and format(mask["max_train_km"], ".10g") == first["max_train_radius_km"],
                f"Changed geographic fold census {key}")
        for side in ("train", "test"):
            cols = [side+"_"+col for col in LABELS.values()]
            require(all(mask[k] == int(alternate[k]) for k in [side, *cols])
                    and mask[side] == sum(mask[k] for k in cols), f"Different row totals {key}")
        require(mask["masked"] == int(alternate["masked"]), f"Changed masking {key}")
        summaries.append(dict(**mask, beyond=len(beyond), beyond_measured=int(first["measured_beyond"]),
                              status=alternate["status"], fold_passed=alternate["design_passed"],
                              fit_passed=alternate["all_site_passed"]))
    require(sum(m["beyond"] for m in summaries) == 377, "Changed total outside geographic radii")
    return summaries


def independent_measurements(sites):
    """Use the published table as the identity and outcome source for the second aggregation."""
    original = reference("extrapolation/sites.csv")
    observed = checked(lambda r: (r["eruption"], r["row_id"]), [r for r in sites if r["kind"] == "measurement"])
    require(len(observed) == 2622 and set(observed) ==
            set(checked(lambda r: (r["eruption"], int(r["row_id"])), original)), "Different measurement roster")
    distal = []
    for prior in original:
        key = prior["eruption"], int(prior["row_id"])
        row = observed[key]
        require(row["fold"] == int(prior["fold"]) and row["cdf_lower"] == row["cdf_upper"]
                and (row["radial"] in ("near", "far")) == (prior["stratum"] == "radial")
                and (row["cdf"] > .975) == bool(int(prior["above_upper"]))
                and (row["cdf"] < .025) == bool(int(prior["below_lower"]))
                and isclose(row["radius_km"], float(prior["radius_km"]), rel_tol=1.e-10)
                and isclose(row["max_train_km"], float(prior["farthest_train_km"]), rel_tol=1.e-10)
                and isclose(row["log_ratio_at_report"], float(prior["log_ratio"]), rel_tol=1.e-10, abs_tol=1.e-10),
                f"Inconsistent measured prediction {key}")
        if prior["stratum"] == "radial":
            distal.append(prior)
    removed = {"campanian-ignimbrite", "mount-st-helens-1980", "cordon-caulle-2011"}
    for cohort, expected in [(distal, (267, 55, 4)), ([r for r in distal if r["eruption"] not in removed],
                                                   (192, 15, 3))]:
        count = (len(cohort), sum(int(r["above_upper"]) for r in cohort),
                 sum(int(r["below_lower"]) for r in cohort))
        require(count == expected, "Different published distal imbalance")
    return distal


def verify_deletions(tables, distal, named):
    """Direct row weights from the historical table, without the nested averaging routine."""
    selected = [r for k in ("summaries", "omissions") for r in tables[k]
                if r["weight"] == "named" and r["population"] == "measurement" and r["margin"] == 0.]
    require(len(selected) == len(set(named.values()))+1, "Missing measured system deletion")
    for row in selected:
        kept = [r for r in distal if named[r["eruption"]] != row["omitted"]]
        surveys, blocks = defaultdict(set), defaultdict(set)
        counts = Counter((r["eruption"], r["fold"]) for r in kept)
        for s, k in counts:
            surveys[named[s]].add(s)
            blocks[s].add(k)
        total = above = below = Fraction(0)
        for r in kept:
            s = r["eruption"]
            weight = Fraction(1, counts[s, r["fold"]]*len(blocks[s])*len(surveys[named[s]])*len(surveys))
            total += weight
            above += weight*int(r["above_upper"])
            below += weight*int(r["below_lower"])
        require(total == 1 and row["target"] == len(kept) and row["units"] == len(surveys)
                and row["imbalance_lo"] == row["imbalance_hi"] == float(above-below)
                and row["high_lo"] == row["high_hi"] == float(above)
                and row["low_lo"] == row["low_hi"] == float(below), "Independent omission check disagrees")


def diagnostics(sites, masks):
    counts = []
    for kind in KINDS:
        for region in ("all", "distal"):
            rows = [r for r in sites if r["kind"] == kind and
                    (region == "all" or r["radial"] in ("near", "far"))]
            counts.append(dict(
                kind=kind, region=region, rows=len(rows),
                cdf_zero=sum(r["cdf"] == 0. for r in rows), cdf_one=sum(r["cdf"] == 1. for r in rows),
                cdf_ties=sum(r["cdf"] in (.025, .975) for r in rows),
                report_high=sum(tail(r["cdf"]) == 1 for r in rows),
                report_low=sum(tail(r["cdf"]) == -1 for r in rows),
                upper_ties=sum(r["cdf_upper"] in (.025, .975) for r in rows),
                mass_underflow=sum(r["underflow"] for r in rows),
                sum_overshoots=sum(r["overshoot"] > 0. for r in rows),
                max_overshoot=max((r["overshoot"] for r in rows), default=None),
                max_upper_residual=max((abs(r["cdf"]-r["event_mass"]) for r in rows if kind == "upper"), default=None),
                undefined_bearing=sum(r["bearing_deg"] is None for r in rows),
                support_ties=sum(r["closest_deg"] == ARC for r in rows),
                measured_ties=sum(r["nearest_measured_deg"] == ARC for r in rows),
                inner_ties=sum(r["radius_km"] == .8*r["max_train_km"] for r in rows),
                rim_ties=sum(r["radius_km"] == r["max_train_km"] for r in rows),
                outer_ties=sum(r["radius_km"] == 1.25*r["max_train_km"] for r in rows),
            ))
    require(len(masks) == 116, "Incomplete fold controls")
    return counts
