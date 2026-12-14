"""Test complementary share hypotheses with single-site and connected-set withholding."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd

from src.empirical_isopach.core import audit, earth, observations
from src.empirical_isopach.models.wrapped_angular import geometry, regional
from . import (enco_pollena_blocks, enco_pollena_components, enco_pollena_fractions, enco_pollena_mask,
               partial_exposure)
from .enco_filters import STUDIES
from .enco_pollena_blocks import blocked_forecast, membership, removals
from .enco_pollena_components import CHECKS, INPUT, MODES, PANELS, forecast, source_table
from .enco_pollena_fractions import NAMES, TOL, fit_shapes, predict, reflected
from .enco_pollena_mask import LABELS, RATIOS, compare_weights


PREVIOUS = STUDIES/"enco-pollena-components"
JOINS = "8d22107fe9eacb420a87c6739741cc1c13c2ed83a4f19367b1c57706b27eb20d"
FORECASTS = "284346154bb5c3ecac6cae9fa929f49c42f3db00455aad058d13c464c619e4f9"
HOLD = ("site", "connected")
IDENTITY = ["panel", "mode", "withholding", "observed_part", "law"]
BASE = ["panel", "mode", "evidence_id", "observed_part"]
METRICS = ["p_"+x for x in LABELS]+["cdf_left", "cdf_right", "primary_brier"]


def version():
    sources = (enco_pollena_blocks, enco_pollena_components, enco_pollena_fractions, enco_pollena_mask,
               partial_exposure, audit, earth, observations, geometry, regional)
    paths = [Path(__file__), STUDIES/"enco-pollena-fractions/design.md", *(Path(m.__file__) for m in sources)]
    return sha256(b"".join(sha256(p.read_bytes()).digest() for p in paths)).hexdigest()


def training(panel, sites, pairs, withholding, k):
    """Derive excluded measurement and share IDs separately before using any target value."""
    key = pairs.cluster.to_numpy() if withholding == "connected" else pairs.source_id.to_numpy()
    ids = sites.cluster.to_numpy() if withholding == "connected" else sites.source_id.to_numpy()
    train = key != key[k]
    removed = sites[ids == key[k]]
    if train[k] or pairs.evidence_id.iloc[k] not in set(removed.evidence_id):
        raise ValueError("Held site remains in the training set")
    m, t = pairs.main_cm.to_numpy(dtype=int)[train], pairs.total_cm.to_numpy(dtype=int)[train]
    shapes = fit_shapes(m, t)
    if fit_shapes(t-m, t) != reflected(shapes):
        raise ArithmeticError("Reflected training likelihood changed")
    info = dict(panel=panel, withholding=withholding, evidence_id=pairs.evidence_id.iloc[k],
                cluster=pairs.cluster.iloc[k], training_rows=len(sites)-len(removed), training_pairs=len(m),
                omitted_ids=" ".join(removed.evidence_id), shapes=" ".join(f"{a},{b}" for a, b in shapes),
                tied_models=len(shapes), boundary=any(max(a, b) == 6 for a, b in shapes))
    return train, shapes, info


def comparisons(first, second):
    """Compare all probabilities and both CDF sides across independent Gaussian factorizations."""
    diffs = []
    for law in NAMES:
        p, c = first[law][:2]
        r, b = second[law][:2]
        diffs.append(np.max(np.abs(p-r)))
        diffs.extend(abs(c[k]-b[k]) for k in ("cdf_left", "cdf_right"))
    if not np.isfinite(diffs).all() or max(diffs) > TOL:
        raise ArithmeticError("Conditional predictions disagree by more than 1e−8")
    return max(diffs)


def score(predictions, actual, observed, meta):
    flags = actual*4 > observed*(4*RATIOS).astype(int)
    baseline = np.mean((predictions["threshold"][0][:3]-flags[:3])**2)
    for law in NAMES:
        prob, cdf, logz, condition = predictions[law]
        if not ((0. <= prob).all() and (prob <= 1.+1.e-12).all() and (np.diff(prob) <= 1.e-11).all()
                and 0. <= cdf["cdf_left"] <= cdf["cdf_right"] <= 1.):
            raise ArithmeticError("Invalid forecast")
        err = (prob-flags)**2
        loss = err[:3].mean()
        columns = {}
        for j, label in enumerate(LABELS):
            columns["p_"+label] = prob[j]
            columns["event_"+label] = int(flags[j])
            columns["brier_"+label] = err[j]
        yield dict(**meta, law=law, observed_cm=observed, total_cm=actual, **columns,
                   primary_brier=loss, difference_from_threshold=loss-baseline, log_normalizer=logz,
                   condition=condition, **cdf)


def one_block(observed, latitude, all_sites, panel, mode, withholding):
    """Fit an ordinary block or just the altered connected-set predictions."""
    pairs = all_sites[all_sites.group == "complete"].reset_index(drop=True)
    data = observed if panel == "with_minima" else observed.subset(~observed.reported_minimum)
    sites = all_sites if panel == "with_minima" else pairs
    targets, changed = removals(data, sites, pairs)
    if withholding == "site":
        primary, direct, law = forecast(data, latitude, targets, mode)
        which, checked = np.arange(len(pairs)), {x: j for j, x in enumerate(CHECKS)}
    else:
        primary, direct, law = blocked_forecast(data, latitude, targets, changed, mode)
        which = np.concatenate([group.complete for group in changed])
        checked = {group.complete[0]: j for j, group in enumerate(changed)}
    official = pd.read_csv(PREVIOUS/"geometry.csv")
    reference = official[(official.panel == panel) & (official["mode"] == mode)].iloc[0]
    if (reference.input_sha256 != INPUT or reference.positions != len(data.xy)
            or reference.shape_prior_sha256 != sha256(law.log_shape_prior.astype("<f8").tobytes()).hexdigest()):
        raise ValueError("Unexpected geometry or prior")
    np.testing.assert_allclose([law.inner_radius_km, law.support, *law.upwind_variance],
                               [reference.inner_radius_km, reference.support,
                                *(reference[f"variance_{i:02d}"] for i in range(16))], rtol=0., atol=1.e-12)
    rows, checks = [], []
    for j, k in enumerate(which):
        train, fitted, info = training(panel, sites, pairs, withholding, k)
        fc = primary.row(j)
        meta = dict(input_sha256=INPUT, **info, mode=mode)
        if k in checked:
            alt = direct.row(checked[k])
            check = compare_weights(k, fc, alt, meta)
        actual = int(pairs.total_cm.iloc[k])
        for arm in ("main", "ash"):
            reading = int(pairs[arm+"_cm"].iloc[k])
            others = pairs[arm+"_cm"].to_numpy(dtype=int)[train]
            sums = pairs.total_cm.to_numpy(dtype=int)[train]
            args = fitted, arm, reading, actual, others, sums
            prediction, diag, fallback = predict(fc, *args, verify=(k in checked and withholding == "site"))
            if fallback:
                raise ArithmeticError("Unexpected empty training-share support at a real target")
            if k in checked:
                verification = dict(check, observed_part=arm, **diag)
                verification["max_prediction_difference"] = comparisons(prediction, predict(alt, *args)[0])
                checks.append(verification)
            rows.extend(score(prediction, actual, reading, dict(meta, observed_part=arm)))
    return pd.DataFrame(rows), pd.DataFrame(checks)


def combine(ordinary, altered):
    """Reuse an ordinary prediction only when all connected training inputs agree."""
    if ordinary.withholding.nunique() != 1 or altered.withholding.nunique() != 1:
        raise ValueError("Conflicting withholding tags")
    changed = set(altered.evidence_id)
    fixed = ordinary[~ordinary.evidence_id.isin(changed)].copy()
    fixed["withholding"] = "connected"
    return pd.concat([ordinary, fixed, altered], ignore_index=True)


def compare_original(data):
    """The old forecasts are read only after all new trials finish."""
    path = PREVIOUS/"forecasts.csv"
    if sha256(path.read_bytes()).hexdigest() != FORECASTS:
        raise ValueError("Changed baseline")
    past = pd.read_csv(path)
    old = data[data.withholding == "site"].copy()
    old = old[(old.law.isin(("uniform", "point", "threshold", "empirical"))) |
              ((old.observed_part == "main") & (old.law == "main_high")) |
              ((old.observed_part == "ash") & (old.law == "ash_high"))]
    old = old.assign(law=old.law.replace({"main_high": "high", "ash_high": "high"}))
    key = BASE+["law"]
    left, right = (x.set_index(key).sort_index() for x in (old, past))
    if len(left) != 2220 or not left.index.equals(right.index):
        raise ValueError("Changed paired test set")
    for name in ("covered_50", "covered_95", "observed_cm", "total_cm"):
        np.testing.assert_array_equal(left[name], right[name])
    abs_diff = (left[METRICS]-right[METRICS]).abs()
    if not (abs_diff <= TOL).all().all():
        raise ArithmeticError("Reproduced prediction discrepancy")
    return abs_diff.groupby(level=["panel", "mode", "observed_part", "law"]).max().reset_index()


def aggregate(rows, planned):
    """No pooling arms. One loss per site and one alternative equal-group summary."""
    expected = len(PANELS)*len(MODES)*len(HOLD)*2*len(NAMES)*37
    if (len(rows) != expected or rows.duplicated(IDENTITY+["evidence_id"]).any()
            or set(rows.law) != set(NAMES) or set(rows.input_sha256) != {INPUT}):
        raise ValueError("Incomplete paired test")
    keys = ["panel", "withholding", "evidence_id"]
    for col in ("omitted_ids", "training_pairs", "training_rows", "shapes", "cluster"):
        check = rows.set_index(keys)[col]
        np.testing.assert_array_equal(check, planned.set_index(keys)[col].reindex(check.index))
    outputs = []
    for key, part in rows.groupby(IDENTITY):
        sites, groups = len(part), part.cluster.nunique()
        if sites != 37 or groups != 30:
            raise ValueError("Unexpected cluster structure")
        d = part.difference_from_threshold
        summed = d.groupby(part.cluster).agg(["count", "sum"])
        deletion = (d.sum()-summed["sum"])/(sites-summed["count"])
        by_threshold = {}
        for label in LABELS:
            by_threshold["events_"+label] = part["event_"+label].sum()
            for prefix in ("p_", "brier_"):
                by_threshold["mean_"+prefix+label] = part[prefix+label].mean()
        outputs.append(dict(**dict(zip(IDENTITY, key, strict=True)), sites=sites, clusters=groups,
                            mean_brier=part.primary_brier.mean(), mean_difference=d.mean(),
                            equal_cluster_brier=part.primary_brier.groupby(part.cluster).mean().mean(),
                            equal_cluster_difference=d.groupby(part.cluster).mean().mean(),
                            deletion_min=deletion.min(), deletion_max=deletion.max(),
                            better=(d < 0.).sum(), tied=(d == 0.).sum(), worse=(d > 0.).sum(),
                            covered_50=part.covered_50.sum(), covered_95=part.covered_95.sum(),
                            mean_cdf_left=part.cdf_left.mean(), mean_cdf_right=part.cdf_right.mean(),
                            underflowed=part.underflowed.sum(), **by_threshold))
    return pd.DataFrame(outputs)


def inputs(root):
    joins, observations, latitude = source_table(root)
    raw = joins.to_csv(index=False, float_format="%.9f").encode()
    if sha256(raw).hexdigest() != JOINS or (PREVIOUS/"joins.csv").read_bytes() != raw:
        raise ValueError("The earlier component join changed")
    groups, edges = membership(joins)
    pairs = groups[groups.group == "complete"].reset_index(drop=True)
    trials = []
    for panel in PANELS:
        sites = groups if panel == "with_minima" else pairs
        for k in range(len(pairs)):
            previous = None
            for tag in HOLD:
                _, _, item = training(panel, sites, pairs, tag, k)
                item["reuse"] = tag == "connected" and item["omitted_ids"] == previous
                previous = item["omitted_ids"]
                trials.append(item)
    return observations, latitude, groups, edges, pd.DataFrame(trials)


def validate_block(frame, planned, panel, mode, tag, diagnostic):
    """Check every target × reveal × law, including when resuming partial runs."""
    batch = planned[(planned.panel == panel) & (planned.withholding == tag) & ~planned.reuse]
    if diagnostic:
        batch = batch.iloc[list(CHECKS)] if tag == "site" else batch.drop_duplicates("cluster")
    keys = ["evidence_id", "observed_part"]
    axes = [batch.evidence_id, ("main", "ash")]
    if not diagnostic:
        keys.append("law")
        axes.append(NAMES)
    expected = pd.MultiIndex.from_product(axes, names=keys)
    if (set(frame.input_sha256) != {INPUT} or set(frame.panel) != {panel}
            or set(frame["mode"]) != {mode} or set(frame.withholding) != {tag}
            or not frame.set_index(keys).index.sort_values().equals(expected.sort_values())):
        raise ValueError("Corrupt or mismatched checkpoint")


def digest(paths):
    return sha256(b"".join(sha256(p.read_bytes()).digest() for p in paths)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    base = args.output/"parts"/version()
    base.mkdir(parents=True, exist_ok=True)
    obs, lat, groups, edges, planned = inputs(args.root)
    table, checks = [], []
    for panel in PANELS:
        for mode in MODES:
            panel_parts = []
            for tag in HOLD:
                start = process_time()
                paths = [base/f"{panel}-{mode}-{tag}-{k}.csv" for k in ("forecasts", "checks")]
                receipt = base/f"{panel}-{mode}-{tag}.sha256"
                if not args.resume or not all(x.is_file() for x in [*paths, receipt]):
                    result = one_block(obs, lat, groups, panel, mode, tag)
                    for frame, path in zip(result, paths, strict=True):
                        tmp = path.with_suffix(".partial")
                        frame.to_csv(tmp, index=False, float_format="%.17g")
                        tmp.replace(path)
                    tmp = receipt.with_suffix(".partial")
                    tmp.write_text(digest(paths)+"\n")
                    tmp.replace(receipt)
                if digest(paths) != receipt.read_text().strip():
                    raise ValueError("The saved forecasts or checks changed")
                for i, path in enumerate(paths):
                    part = pd.read_csv(path)
                    validate_block(part, planned, panel, mode, tag, bool(i))
                    (panel_parts if not i else checks).append(part)
                print(panel, mode, tag, "CPU s", process_time()-start, flush=True)
            table.append(combine(*panel_parts))
    rows = pd.concat(table, ignore_index=True).sort_values(IDENTITY+["evidence_id"])
    summary = aggregate(rows, planned)
    control = compare_original(rows)
    diagnostics = pd.concat(checks, ignore_index=True)
    if len(diagnostics) != 60 or diagnostics.prediction_error.notna().sum() != 36:
        raise ValueError("Missing comparison or integration checks")
    for name, frame in (("checks", diagnostics), ("links", edges), ("training", planned),
                        ("groups", groups[["evidence_id", "source_id", "group", "cluster"]]),
                        ("scores", summary), ("replication", control)):
        frame.to_csv(args.output/(name+".csv"), index=False, float_format="%.16g")
    rows.to_csv(args.output/"forecasts.csv.gz", index=False, float_format="%.16g",
                compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    main()
