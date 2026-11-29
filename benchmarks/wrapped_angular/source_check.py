"""Test broad-field prediction under four geological source-neighborhood conventions."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.fitting import source_for
from src.empirical_isopach.models.wrapped_angular.source import coordinates
from src.empirical_isopach.models.wrapped_angular.regional import Posterior
from src.empirical_isopach.models.wrapped_angular.validation import partitions

RADII = (0.0, 1.0, 1.5, 2.0, 3.0)


def trial(record):
    data, meta = audited_data(record["path"])
    source = source_for(meta, data)
    lat = meta["vent_lonlat"][1]

    def distance(rows):
        if not source or source["area_km2"] is None:
            return np.full(len(rows.xy), np.inf)
        return np.linalg.norm(coordinates(rows.xy, source), axis=1)

    rows = []
    for fold, train, held in partitions(data, meta, record["path"], "geographic"):
        train_r = distance(train)
        test = held.subset(distance(held) >= max(RADII))
        if not len(test.xy):
            continue
        cache = {}
        for r in RADII:
            retained = train_r >= r
            key = retained.tobytes()
            if key not in cache:
                field = Posterior.fit(train.subset(retained), lat)
                prediction = field.distribution(test.xy, True, test.log_sd)
                scores = prediction.score(test)
                cdf = prediction.cdf(test.log_value)
                cache[key] = (
                    -scores.mean(),
                    np.mean(((cdf >= 0.025) & (cdf <= 0.975))[~test.censored])
                    if (~test.censored).any()
                    else np.nan,
                )
            nll, coverage = cache[key]
            rows.append(
                dict(
                    slug=record["slug"],
                    input_sha256=meta["input_sha256"],
                    fold=fold,
                    radius=r,
                    removed_rows=" ".join(map(str, train.row_ids[~retained])),
                    training_sites=retained.sum(),
                    held_sites=len(test.xy),
                    held_rows=" ".join(map(str, test.row_ids)),
                    nll=nll,
                    coverage95=coverage,
                )
            )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    rows = []
    for rec in datasets():
        rows.extend(trial(rec))
        print(rec["slug"], flush=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
