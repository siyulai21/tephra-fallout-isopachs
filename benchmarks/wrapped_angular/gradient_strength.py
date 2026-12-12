"""Sensitivity to replacing geometric mean directional support by the product."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import TILT_ONLY, Continuation
from src.empirical_isopach.models.wrapped_angular.regional import Posterior
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from .catalogue import result_home
from .field_validation import input_kinds
from .gradient_review import membership, score_events


def product_support(train, latitude):
    axis = EarthDomain.wgs84(latitude).axis_scale
    geometry = Continuation.from_training(TILT_ONLY, train.xy, axis)
    return replace(geometry, gradient=geometry.gradient ** 2)


def geographic(record):
    """Rescore the signed geographic splits only, using the same field qualifiers."""
    data, meta = audited_data(record["path"])
    lat = meta["vent_lonlat"][1]
    ref = result_home(record)
    original = pd.read_csv(ref / "heldout.csv.gz", converters={k: float for k in ("cdf", "bed_median_cm", "log_score")})
    original = original[original.design == "geographic"]
    events = []
    for name, (train_ids, test_ids) in membership(ref).items():
        design, fold = name.split("-")
        if design != "geographic":
            continue
        train = data.subset(np.isin(data.row_ids, train_ids))
        test = data.subset(np.isin(data.row_ids, test_ids))
        geometry = product_support(train, lat)
        rows = original[original.fold == int(fold)].set_index("row_id")
        if sorted(rows.index) != sorted(test.row_ids) or len(train.xy) != len(train_ids):
            raise ValueError("Inconsistent edition or geographic split")
        rows = rows.loc[test.row_ids, ["design", "fold", "kind", "log_score", "cdf", "bed_median_cm"]].copy()
        passed = True
        if geometry.gradient:
            fit = Posterior.fit(train, lat, continuation=geometry)
            bed = fit.distribution(test.xy, True, test.log_sd)
            rows["log_score"] = bed.score(test)
            rows["cdf"] = bed.cdf(test.log_value)
            rows["bed_median_cm"] = np.exp(bed.quantile(.5))
            passed = numerical_checks(fit.detail)["passed"]
        events.append(rows.reset_index().assign(support=geometry.gradient, passed=passed))
    combined = pd.concat(events, ignore_index=True)
    slug = record["slug"]
    scores = next(score_events(input_kinds(record["path"].read_bytes()), combined.copy(), data))
    summary = dict(slug=slug, input_sha256=meta["input_sha256"], passed=bool(combined.passed.all()), **scores)
    print(slug, summary["passed"], flush=True)
    return combined.assign(slug=slug), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    records = sorted(datasets(), key=lambda r: r["slug"])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(geographic, records))
    pd.DataFrame([r[1] for r in results]).to_csv(args.output / "strength.csv", index=False, float_format="%.12g")
    pd.concat([r[0] for r in results]).to_csv(
        args.output / "strength-predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    main()
