"""Evaluate point readings, ranges and central intervals for a single latent or observed site."""

import numpy as np

from . import calibration_borshchevo_probability as prob
from .calibration_receipts import require

DISK = "continuous_disk"


def statuses(base, left, right, *, below=False, zero=False):
    args = dict(open_right=below, open_left=zero)
    raw = prob.outcomes(left, right, **args)
    widened = prob.sensitive(left, right, **args)
    require(set(raw) <= set(widened), "Sensitivity gained a decision")
    status = widened[0] if len(widened) == 1 else "unresolved"
    return dict(**base, cdf_lower=left, cdf_upper=right, raw="|".join(raw),
                compatible="|".join(widened), status=status)


def compare_cdfs(law, lower, upper, engine, field, sites):
    direct, ranges = [], []
    values = {}
    largest = 0.
    for i, t in enumerate(prob.READINGS):
        x = np.log(t)
        point = law.cdf(x)
        lo, hi = lower.cdf(x)[0], upper.cdf(x)[0]
        largest = max(largest, float(np.max(np.abs(point-engine[i]))))
        require(lo <= hi and lo-prob.CDF_ERROR <= point.min() <= point.max() <= hi+prob.CDF_ERROR,
                "CDF outside the continuous disk bound")
        for site, p in zip(sites, point, strict=True):
            values[site, t] = p, p
        values[DISK, t] = lo, hi
    require(np.isfinite(engine).all() and largest <= prob.CDF_ERROR, "Historical CDF disagreement")
    for site in (*sites, DISK):
        key = dict(field=field, site=site)
        for t in prob.READINGS:
            direct.append(statuses(dict(**key, thickness_cm=t), *values[site, t]))
        for scenario, lo, hi, closed in prob.RANGES:
            left = 0. if not lo else values[site, lo][0]
            right = values[site, hi][1]
            base = dict(**key, scenario=scenario, lower_cm=lo, upper_cm=hi, closed_lower=lo > 0.,
                        closed_upper=closed)
            ranges.append(statuses(base, left, right, below=not closed, zero=not lo))
    return direct, ranges, largest


def invert(law, lower, upper, field, sites):
    """The lowest inverse uses the upper CDF. Swapping these is an error."""
    rows = []
    for p in prob.LEVELS:
        x, error, minus, plus = law.inverse(p)
        a, ea, ma, pa = upper.inverse(p)
        b, eb, mb, pb = lower.inverse(p)
        require(a[0] <= b[0]+prob.LOG_ERROR and a[0]-2.*prob.LOG_ERROR <= x.min()
                and x.max() <= b[0]+2.*prob.LOG_ERROR, "Sample quantile outside disk limits")
        for site, lo, hi, err, m, r in zip(
            (*sites, DISK), np.r_[x, a], np.r_[x, b], np.r_[error, max(ea[0], eb[0])],
            np.r_[minus, min(ma[0], mb[0])], np.r_[plus, min(pa[0], pb[0])], strict=True
        ):
            row = dict(field=field, site=site, probability=p, log_lower=lo, log_upper=hi,
                       lower_cm=np.exp(lo), upper_cm=np.exp(hi), cdf_error=err,
                       left_margin=m, right_margin=r, sensitive_lower_cm=np.exp(lo-prob.LOG_ERROR),
                       sensitive_upper_cm=np.exp(hi+prob.LOG_ERROR))
            if p == .975:
                row["ratio_to_upper"] = 12./row["upper_cm"]
                row["sensitive_ratio_lower"] = 12./row["sensitive_upper_cm"]
            rows.append(row)
    return rows


def analyse(field, sites, law, bounds, model_cdf, archived):
    lower, upper = prob.envelope(law, **bounds)
    levels, ranges, err = compare_cdfs(law, lower, upper, model_cdf, field, sites)
    quantiles = invert(law, lower, upper, field, sites)
    nominal = {r["probability"]: r for r in quantiles if r["site"] == "nominal"}
    key = "bed_median_cm" if field == "bed" else "primary_median_cm"
    median_error = abs(np.log(archived[key])-nominal[.5]["log_lower"])
    require(median_error <= 1.e-8, "Reconstructed median failed the original log comparison")
    shifts = np.abs(law.mean-law.mean[:, :1]).max(axis=1)
    scales = np.abs(law.left-law.left[:, :1]).max(axis=1)
    summary = dict(field=field, minimum_sd=law.left.min(), cdf_vs_engine=err,
                   cdf_residual=max(r["cdf_error"] for r in quantiles),
                   left_margin=min(r["left_margin"] for r in quantiles),
                   right_margin=min(r["right_margin"] for r in quantiles),
                   median_log_error=median_error, max_mean_shift=shifts.max(), max_sd_shift=scales.max(),
                   min_mean_slack=np.min(bounds["mean_limit"]-shifts),
                   min_sd_slack_first=np.min(bounds["sd_first"]-scales),
                   min_sd_slack_second=np.min(bounds["sd_second"]-scales))
    if field == "bed":
        at_12 = next(r for r in levels if r["site"] == "nominal" and r["thickness_cm"] == 12.)
        delta = abs(archived["cdf"]-at_12["cdf_lower"])
        require(delta <= prob.CDF_ERROR and np.all(np.asarray(bounds["floor"])**2 >= .045-1.e-15),
                "B5 archive probability or noise floor failed")
        ceiling = prob.archive_upper(archived["cdf"])
        require(nominal[.975]["sensitive_lower_cm"] <= ceiling,
                "Inconsistency with the independent Jensen limit")
        summary.update(cdf_12_error=delta, archive_upper_cm=ceiling)
    return dict(cuts=levels, intervals=ranges, quantiles=quantiles, checks=[summary])
