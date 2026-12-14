"""Turn the paired moment records into simultaneous local posterior comparisons."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from .calibration_marginal_ratio import BLOCKS, PAIRS, limits
from .calibration_marginal_sampling import SINGLES
from .calibration_marginal_sites import CUTS, FIXED, QUANTILES, ROLES, SHAPE, locations
from .calibration_receipts import require

MOMENTS = ("denominator", "numerator", "constant", "cross", "square")
TOL = 1.e-10


def geometry(record, arrays):
    """Check archived site selection independently of the input table's later editions."""
    data = SimpleNamespace(xy=arrays["station_xy"], row_ids=arrays["row_ids"],
                           censored=arrays["censored"], reported_minimum=arrays["reported_minimum"])
    reference = record["reference"]
    require(data.xy.shape == (reference["sites"], 2)
            and len(data.row_ids) == len(np.unique(data.row_ids)) == len(data.xy)
            and data.censored.sum() == reference["bounds"]
            and data.reported_minimum.sum() == reference["minima"]
            and (~data.reported_minimum & ~data.censored).sum() == reference["measured"],
            "Changed survey positions or reporting classes")
    xy, rows = locations(data, record["latitude"])
    require(rows == record["sites"], "Changed registered probes")
    np.testing.assert_array_equal(xy, arrays["xy"])
    cuts = arrays["cuts"]
    packet = arrays["packet"]
    require(cuts.shape == packet.shape == SHAPE and np.isfinite(cuts).all()
            and np.all(np.diff(cuts[:, len(FIXED):], axis=1) > 0.), "Bad packet thresholds")
    np.testing.assert_array_equal(cuts[:, :len(FIXED)], np.tile(np.log(FIXED), (SHAPE[0], 1)))
    residual = np.max(np.abs(packet[:, len(FIXED):]-QUANTILES))
    require(residual < 1.e-9 and residual == record["packet"]["packet_cdf_error"],
            "Changed packet quantile residual")
    cdf_check(packet, cuts)


def cdf_check(values, cuts):
    require(values.shape == SHAPE and np.all((-TOL <= values) & (values <= 1.+TOL)), "Probability out of range")
    ordered = np.take_along_axis(values, np.argsort(cuts, axis=1), axis=1)
    require(np.all(np.diff(ordered, axis=1) >= -TOL), "Nonmonotone CDF")


def point(record, arrays, point_check):
    details = record["details"]
    full, retained = arrays["point_cdf"]
    cdf_check(retained, arrays["cuts"])
    restricted = np.abs(retained-arrays["packet"])
    support = details["omitted"]
    require(details["retained"] == point_check.retained_components and details["smallest_variance"] > 0.
            and abs(1.-support-point_check.retained_mass) <= TOL, "Changed point selection")
    excess = np.abs(full-arrays["packet"]).max()-support
    require(restricted.max() <= 1.e-8 and excess <= 1.e-8, "Point control discrepancy")
    return (full, full, full), dict(support_loss=support, restriction_error=float(restricted.max()),
                                   cdf_over_support=float(excess))


def bounded(name, record, arrays):
    details = record["details"]
    valid = (details["ratio_error"] <= 1.e-9 and details["max_log_ratio"] <= 0.
             and details["event_error"] <= 1.e-8 and details["smallest_variance"] > 0.
             and 0 <= details["underflows"] < 2*PAIRS)
    require(valid, "Proposal control failed")
    for field in MOMENTS:
        expected = (BLOCKS,) if field in ("denominator", "square") else (BLOCKS, *SHAPE)
        require(arrays[field].shape == expected, "Changed block shape")
    require(np.all(arrays["denominator"] <= 2*PAIRS/BLOCKS+TOL) and arrays["denominator"].sum() > 0.,
            "Invalid sample denominator")
    estimate, lo, hi = limits(arrays)
    details = dict(mean_ratio=float(arrays["denominator"].sum()/(2*PAIRS)),
                   widest=float((hi-lo).max()))
    require(("quadrature" in arrays) == (name in SINGLES), "Changed one-event controls")
    if name in SINGLES:
        q = arrays["quadrature"]
        require(len(q) in (2, 4) and record["details"]["quadrature_omitted"] <= 1.e-10,
                "Invalid control orders or mass")
        for checked in q:
            cdf_check(checked, arrays["cuts"])
        initial = float(np.abs(q[0]-q[1]).max())
        final = float(np.abs(q[-1]-q[-2]).max())
        excess = float(max(0., np.max(q[-1]-hi), np.max(lo-q[-1])))
        require((len(q) == 4) == (initial > 1.e-7), "Unregistered quadrature refinement")
        details.update(initial_change=initial, final_change=final, outside=excess)
    return (estimate, lo, hi), details


def agreement(low, high, level):
    return "above" if low > level else "below" if high < level else "open"


def comparisons(base, arrays, probabilities):
    estimate, lower, upper = probabilities
    levels, intervals = [], []
    for i, role in enumerate(ROLES):
        for j, label in enumerate(CUTS):
            q = arrays["packet"][i, j]
            delta = estimate[i, j]-q
            lo = lower[i, j]-q
            hi = upper[i, j]-q
            abs_min, abs_max = max(0., lo, -hi), max(abs(lo), abs(hi))
            levels.append(dict(
                **base, role=role, threshold=label, kind="fixed" if j < len(FIXED) else "quantile",
                log_threshold_cm=arrays["cuts"][i, j], packet=q, full=estimate[i, j],
                full_lower=lower[i, j], full_upper=upper[i, j], difference=delta, lower=lo, upper=hi,
                absolute=abs(delta), absolute_lower=abs_min, absolute_upper=abs_max,
                sign=agreement(lo, hi, 0.), vs_001=agreement(abs_min, abs_max, .01),
                vs_0025=agreement(abs_min, abs_max, .025)))
        low, high = len(FIXED), len(CUTS)-1
        full = estimate[i, high]-estimate[i, low]
        lo = max(0., lower[i, high]-upper[i, low])
        hi = min(1., upper[i, high]-lower[i, low])
        intervals.append(dict(**base, role=role, packet=arrays["packet"][i, high]-arrays["packet"][i, low],
                              full=full, lower=lo, upper=hi, vs_nominal=agreement(lo, hi, .95)))
    return levels, intervals


def summaries(levels):
    """Each survey contributes one mean per probe and threshold type."""
    statistics, differences = [], []
    keys = ["absolute", "absolute_lower", "absolute_upper"]
    require(len(levels) == 29*np.prod(SHAPE) and not levels.duplicated(["survey", "role", "threshold"]).any(),
            "Missing or repeated marginal scores")
    for (bounded_survey, kind), block in levels.groupby(["bounded", "kind"]):
        n = 22 if bounded_survey else 7
        k = len(FIXED) if kind == "fixed" else len(QUANTILES)
        require(len(block) == len(ROLES)*n*k and block.survey.nunique() == n,
                "Unbalanced marginal CDF group")
        base = dict(bounded=bounded_survey, kind=kind, surveys=n, levels=k)
        cases = {}
        for role in ROLES:
            group = block[block.role == role]
            by_survey = group.groupby("survey")[keys]
            require((by_survey.size() == k).all() and len(by_survey) == n, "Missing probe roles")
            cases[role] = by_survey.mean()
            mean, low, high = cases[role].mean()
            worst = group.loc[group.absolute.idxmax()]
            statistics.append(dict(
                **base, role=role, mean=mean, mean_lower=low, mean_upper=high,
                maximum=worst.absolute, maximum_lower=group.absolute_lower.max(),
                maximum_upper=group.absolute_upper.max(), peak_survey=worst.survey,
                peak_threshold=worst.threshold, above_001=int((group.vs_001 == "above").sum()),
                above_0025=int((group.vs_0025 == "above").sum()), separated=int((group.sign != "open").sum()),
                comparisons=len(group)))
        at_sites = (cases[ROLES[0]]+cases[ROLES[1]])/2.
        for role in ROLES[-2:]:
            gap = cases[role]
            delta = (gap.absolute-at_sites.absolute).mean()
            low = (gap.absolute_lower-at_sites.absolute_upper).mean()
            high = (gap.absolute_upper-at_sites.absolute_lower).mean()
            require(low-TOL <= delta <= high+TOL, "Crossed marginal difference")
            differences.append(dict(**base, role=role, observed=at_sites.absolute.mean(), gap=gap.absolute.mean(),
                                    difference=delta, lower=low, upper=high, sign=agreement(low, high, 0.)))
    require(len(statistics) == 20 and len(differences) == 8, "Incomplete role summary")
    return pd.DataFrame(statistics), pd.DataFrame(differences)
