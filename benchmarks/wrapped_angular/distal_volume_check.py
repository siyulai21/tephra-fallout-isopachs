"""Forecast held distal stations with volume continuations fitted only on the training geography."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.fitting import fit, source_for, source_mask
from src.empirical_isopach.models.wrapped_angular.validation import partitions
from src.empirical_isopach.thickness_area.contours import rank_table, select_ranks, superlevels
from src.empirical_isopach.thickness_area.estimates import DIRECT, FAMILIES, fit_band
from src.empirical_isopach.visualization.deposit_field import polar_nodes, PolarField


def trial(record):
    data, meta = audited_data(record["path"])
    source = source_for(meta, data)
    ((_, train, test),) = partitions(data, meta, record["path"], "distal")
    latitude = meta["vent_lonlat"][1]
    deposit, posterior, direct, _ = fit(train, latitude, source, target=test, refined_source=False)
    ri, xy, axis = polar_nodes(train, latitude, 193, 240)
    bank = deposit.regional
    values = np.concatenate(
        [bank.distribution(pts).quantile(0.5) for pts in np.array_split(xy, max(1, len(xy) // 96))]
    )
    centre = bank.distribution(np.zeros((1, 2))).quantile(0.5)
    field = PolarField(ri, np.r_[np.repeat(centre, 240), values].reshape(len(ri), 240) / np.log(10.0), axis)
    ranks, _, _ = rank_table(field, train.subset(~source_mask(train.xy, source)))
    indices = select_ranks(ranks, 0.5)
    screen = "survey-majority"
    if not len(indices):
        indices, screen = select_ranks(ranks, 0.0), "site-brackets-only"
    bed = posterior.distribution(test.xy, True, test.log_sd)
    regional_t = np.exp(bank.distribution(test.xy).quantile(0.5))
    site_area, _, _ = superlevels(field, regional_t)
    x = np.sqrt(site_area)
    curves, outer, outer_x = {}, np.nan, np.nan
    if len(indices):
        band = ranks.iloc[indices]
        _, curves, _ = fit_band(band, np.sqrt(np.pi) * ri[-1], 0.0)
        outer, outer_x = band.thickness_cm.iloc[0], band.sqrt_area_km.iloc[0]
    else:
        screen = "no supported band"
    change = (x > outer_x) & ~source_mask(test.xy, source)
    frames = []
    for name in (DIRECT, *FAMILIES):
        delta = np.zeros(len(x))
        if name in curves and change.any():
            law = curves[name]
            delta[change] = (
                law.predict_log(x[change]) - law.predict_log(outer_x) + np.log(outer / regional_t[change])
            )
        shifted = replace(
            test, log_value=test.log_value - delta, interval_log_upper=test.interval_log_upper - delta
        )
        logp = np.where(delta != 0, bed.score(shifted), direct["log_score"])
        cdf = np.where(delta != 0, bed.cdf(shifted.log_value), direct["cdf"])
        frames.append(
            pd.DataFrame(
                dict(
                    slug=record["slug"],
                    input_sha256=meta["input_sha256"],
                    method=name,
                    screen=screen,
                    train_sites=len(train.xy),
                    row_id=test.row_ids,
                    kind=direct["kind"],
                    selected_ranks=len(indices),
                    anchor_cm=outer,
                    site_sqrt_area_km=x,
                    changed=delta != 0,
                    shift_log_cm=delta,
                    nll=-logp,
                    cdf=cdf,
                    coverage95=np.where(~test.censored, (cdf >= 0.025) & (cdf <= 0.975), np.nan),
                )
            )
        )
    return pd.concat(frames)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frames = []
    for record in datasets():
        frames.append(trial(record))
        print(record["slug"], flush=True)
    events = pd.concat(frames)
    events.to_csv(
        args.output / "distal-predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    blocks = events.groupby(["slug", "method"], as_index=False).agg(
        nll=("nll", "mean"),
        coverage95=("coverage95", "mean"),
        held=("row_id", "size"),
        changed=("changed", "sum"),
        screen=("screen", "first"),
    )
    blocks.to_csv(args.output / "distal-by-eruption.csv", index=False)


if __name__ == "__main__":
    main()
