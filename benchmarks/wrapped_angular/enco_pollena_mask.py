"""Score the two registered Pollena masking panels and retain every prediction."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd

from benchmarks import mediterranean_airfall
from src.empirical_isopach.core import audit, earth, observations
from src.empirical_isopach.models.wrapped_angular import geometry, regional
from . import enco_pollena_components, partial_exposure
from .enco_pollena_components import (
    CHECKS, INPUT, MODES, PANELS, check_tilt, forecast, source_table, tail,
)


RATIOS = np.array([1.25, 2., 5., 10., 20.])
LABELS = ("1_25", "2", "5", "10", "20")
LAWS = ("point", "threshold", "uniform", "high", "empirical")
KEY = ["panel", "mode", "observed_part", "law"]


def discrete(total, part, peer_total, peer_part):
    """Use integer cross-products for the empirical CDF and exact ties.

    Generalized inverse quantiles use one-based rank ceil(n*p). Comparing
    each empirical ratio to the target ratio requires only the sign of the
    integer cross-product difference. This also covers a deterministic law.
    """
    a, b = np.asarray(peer_total, dtype=np.int64), np.asarray(peer_part, dtype=np.int64)
    if (a.ndim != 1 or not len(a) or b.shape != a.shape or (b <= 0).any()
            or (a < b).any() or not total >= part > 0):
        raise ValueError("Positive and ordered total and component counts required")
    # All ratios are multiples of one quarter. No binary approximation of ties.
    pred = (a[:, None]*4 > b[:, None]*(4*RATIOS).astype(int)).mean(axis=0)
    compare = np.sort(a*part-b*total)

    def contains(p):
        lo, hi = np.ceil(len(a)*np.array([p, 1.-p])).astype(int)-1
        return bool(compare[lo] <= 0 <= compare[hi])

    return pred, dict(cdf_left=np.mean(compare < 0), cdf_right=np.mean(compare <= 0),
                      covered_50=contains(.25), covered_95=contains(.025),
                      log_min_probability=None, underflowed=0)


def continuous(log_prob):
    """Final evaluation point is the held sum. Others are fixed thresholds."""
    p = np.exp(log_prob[:-1])
    cdf = -np.expm1(log_prob[-1])
    if (np.diff(p) > 1.e-11).any() or not 0. <= cdf <= 1.:
        raise ArithmeticError("Invalid conditional distribution")
    return p, dict(cdf_left=cdf, cdf_right=cdf, covered_50=.25 <= cdf <= .75,
                   covered_95=.025 <= cdf <= .975, log_min_probability=log_prob.min(),
                   underflowed=int((p == 0.).sum()))


def compare_weights(k, base, alt, meta):
    """Check direct, unpartitioned conditioning at three registered sites."""
    tv = .5*np.abs(np.exp(base.logw)-np.exp(alt.logw)).sum()
    if tv > 1.e-8:
        raise ArithmeticError("Training weight discrepancy")
    np.testing.assert_allclose(base.mu, alt.mu, atol=1.e-8, rtol=1.e-10)
    np.testing.assert_allclose(base.var, alt.var, atol=1.e-9, rtol=1.e-10)
    return dict(**meta, position=k, components=len(base.logw), total_variation=tv,
                max_log_weight_difference=np.max(np.abs(base.logw-alt.logw)),
                max_mean_difference=np.max(np.abs(base.mu-alt.mu)),
                max_variance_difference=np.max(np.abs(base.var-alt.var)),
                max_prediction_difference=0., target_perturbation_factor=11.)


def assess(data, latitude, pairs, panel, mode):
    """One model, one set of fixed training sites, both complementary masks."""
    if panel not in PANELS or mode not in MODES:
        raise ValueError("Unregistered training panel or transport")
    if partial_exposure.LAWS != {"point": None, "threshold": 0., "uniform": 1., "high": 3.}:
        raise ValueError("Changed partial-report models")
    d = data if panel == "with_minima" else data.subset(~data.reported_minimum)
    index = {r: i for i, r in enumerate(d.row_ids)}
    pos = np.array([index[x] for x in pairs.fitting_row])
    main, direct, geom = forecast(d, latitude, pos, mode)
    meta = dict(input_sha256=INPUT, panel=panel, mode=mode)
    geometry = dict(**meta, positions=len(d.xy), training_rows=len(d.xy)-1,
                    training_minima=int(d.reported_minimum.sum()), components=main.logw.shape[1],
                    inner_radius_km=geom.inner_radius_km, support=geom.support,
                    shape_prior_sha256=sha256(geom.log_shape_prior.astype("<f8").tobytes()).hexdigest(),
                    **{f"variance_{i:02d}": x for i, x in enumerate(geom.upwind_variance)})
    totals = pairs.total_cm.to_numpy(dtype=int)
    forecasts, checks = [], []
    for k, site in enumerate(pairs.itertuples(index=False)):
        info = dict(**meta, evidence_id=site.evidence_id)
        fc = main.row(k)
        if k in CHECKS:
            alt = direct.row(CHECKS.index(k))
            checks.append(compare_weights(k, fc, alt, info))
        peers = np.arange(len(totals)) != k
        actual = totals[k]
        for mask in ("main", "ash"):
            reported = pairs[mask+"_cm"].to_numpy(dtype=int)
            part = reported[k]
            if not 0 < part < actual:
                raise ValueError("A paired target must have both components positive")
            ell = np.log(part)
            binary = actual*4 > part*(4*RATIOS).astype(int)
            levels = np.r_[ell+np.log(RATIOS), np.log(actual)]
            event = replace(d.subset([pos[k]]), log_value=np.array([ell]),
                            censored=np.array([True]), lower_censored=np.array([True]))
            laws = {"point": discrete(actual, part, [1], [1]),
                    "empirical": discrete(actual, part, totals[peers], reported[peers])}
            for law in ("threshold", "uniform", "high"):
                rate = partial_exposure.LAWS[law]
                lp = tail(fc, ell, levels, rate)
                laws[law] = continuous(lp)
                if k in CHECKS:
                    check_tilt(fc, event, rate)
                    other = tail(alt, ell, levels, rate)
                    gap = np.max(np.abs(np.exp(lp)-np.exp(other)))
                    checks[-1]["max_prediction_difference"] = max(gap, checks[-1]["max_prediction_difference"])
                    if gap > 1.e-8:
                        raise ArithmeticError("Different predictive probabilities in the single-step check")
            ref = ((laws["threshold"][0][:3]-binary[:3])**2).mean()
            for law in LAWS:
                prediction, details = laws[law]
                errors = (prediction-binary)**2
                columns = {}
                for j, label in enumerate(LABELS):
                    columns["p_"+label] = prediction[j]
                    columns["event_"+label] = int(binary[j])
                    columns["brier_"+label] = errors[j]
                forecasts.append(dict(**info, observed_part=mask, law=law, observed_cm=part,
                                      total_cm=actual, **columns, primary_brier=errors[:3].mean(),
                                      difference_from_threshold=errors[:3].mean()-ref, **details))
    return pd.DataFrame(forecasts), pd.DataFrame(checks), pd.DataFrame([geometry])


def aggregate(table, targets):
    """One equal-site mean per mask, panel, law and transport. No pooled masks."""
    if (len(table) != 37*2*len(PANELS)*len(MODES)*len(LAWS)
            or table.duplicated(KEY+["evidence_id"]).any() or set(table.input_sha256) != {INPUT}
            or set(table["mode"]) != set(MODES) or set(table.panel) != set(PANELS)
            or set(table.law) != set(LAWS) or set(table.observed_part) != {"main", "ash"}
            or len(targets) != 37 or set(table.evidence_id) != set(targets)):
        raise ValueError("Incomplete paired-site forecasts")
    rows = []
    for (panel, mode, part, law), group in table.groupby(KEY, sort=False):
        n = len(group)
        if n != 37 or set(group.evidence_id) != set(targets):
            raise ValueError("Incomplete group")
        delta = group.difference_from_threshold.to_numpy()
        delete = (delta.sum()-delta)/(n-1)
        scores = {}
        for label in LABELS:
            scores["events_"+label] = int(group["event_"+label].sum())
            scores["mean_p_"+label] = group["p_"+label].mean()
            scores["mean_brier_"+label] = group["brier_"+label].mean()
        rows.append(dict(panel=panel, mode=mode, observed_part=part, law=law, sites=n,
                         mean_brier=group.primary_brier.mean(), mean_difference=delta.mean(),
                         better=int((delta < 0.).sum()), tied=int((delta == 0.).sum()),
                         worse=int((delta > 0.).sum()), deletion_low=delete.min(), deletion_high=delete.max(),
                         covered_50=int(group.covered_50.sum()), covered_95=int(group.covered_95.sum()),
                         mean_cdf_left=group.cdf_left.mean(), mean_cdf_right=group.cdf_right.mean(),
                         underflowed=int(group.underflowed.sum()), **scores))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue a partial run with identical source")
    args = parser.parse_args()
    joins, data, latitude = source_table(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    joins.to_csv(args.output / "joins.csv", index=False, float_format="%.9f")
    complete = joins[joins.group == "complete"]
    modules = (enco_pollena_components, partial_exposure, mediterranean_airfall, audit,
               earth, observations, geometry, regional)
    script = [Path(__file__), *(Path(module.__file__) for module in modules)]
    version = sha256(b"".join(sha256(p.read_bytes()).digest() for p in script)).hexdigest()
    parts = args.output / "parts" / version
    parts.mkdir(parents=True, exist_ok=True)
    cohorts = {"forecasts": [], "checks": [], "geometry": []}
    for panel in PANELS:
        for mode in MODES:
            start = process_time()
            paths = [parts / f"{panel}-{mode}-{suffix}.csv" for suffix in cohorts]
            if not args.resume or not all(p.is_file() for p in paths):
                result = assess(data, latitude, complete, panel, mode)
                for table, path in zip(result, paths, strict=True):
                    temp = path.with_suffix(".partial")
                    table.to_csv(temp, index=False, float_format="%.16g")
                    temp.replace(path)
            for series, path in zip(cohorts.values(), paths, strict=True):
                frame = pd.read_csv(path, dtype=str, keep_default_na=False)
                if (set(frame.input_sha256) != {INPUT} or set(frame.panel) != {panel}
                        or set(frame["mode"]) != {mode}):
                    raise ValueError("Different training identity in checkpoint")
                series.append(frame)
            print(panel, mode, "CPU s", process_time()-start, flush=True)
    for name, frames in cohorts.items():
        pd.concat(frames, ignore_index=True).to_csv(args.output / (name+".csv"), index=False)
    forecasts = pd.read_csv(args.output / "forecasts.csv", converters={"difference_from_threshold": float})
    aggregate(forecasts, complete.evidence_id).to_csv(
        args.output / "scores.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    main()
