"""Replay YTT directional reach under the field team's alternative readings."""

import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.fitting import fit, source_for


def edition(data, ids, changes):
    retained = np.ones(len(ids), bool)
    values = data.log_value.copy()
    bound, lower, hi, minimum = (
        v.copy()
        for v in (data.censored, data.lower_censored, data.interval_log_upper, data.reported_minimum)
    )
    for row in changes.itertuples():
        j = np.flatnonzero(ids == row.record_id).item()
        if row.action == "omit":
            retained[j] = False
        elif row.action == "measurement":
            values[j] = np.log(float(row.replacement_cm))
            bound[j], lower[j], hi[j], minimum[j] = False, False, np.nan, False
        elif row.action == "interval":
            lo, upper = map(
                float,
                str(row.replacement_cm).split("–")
                if "–" in str(row.replacement_cm)
                else str(row.replacement_cm).split("-"),
            )
            values[j], hi[j], bound[j], lower[j], minimum[j] = np.log(lo), np.log(upper), True, True, False
        else:
            raise ValueError(row.action)
    return replace(
        data,
        log_value=values,
        censored=bound,
        lower_censored=lower,
        interval_log_upper=hi,
        reported_minimum=minimum,
    ).subset(retained)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    rec = next(r for r in datasets() if r["slug"] == "ytt")
    data, meta = audited_data(rec["path"])
    source = source_for(meta, data)
    changes = pd.read_csv("data/audits/YTT/second-review/sensitivity-cases.csv", keep_default_na=False)
    ids = pd.read_csv(rec["path"]).EvidenceID.iloc[data.row_ids - 2].to_numpy()
    bearings = np.arange(0, 360, 45)
    r = np.r_[0.0, np.geomspace(0.2, 8000, 360)]
    theta = np.deg2rad(bearings)
    xy = (r[None, :, None] * np.stack((np.sin(theta), np.cos(theta)), axis=1)[:, None, :]).reshape(-1, 2)
    rows = []
    cases = [("principal", changes.iloc[:0]), *changes.groupby("scenario")]
    for scenario, change in cases:
        subset = edition(data, ids, change)
        deposit, _, _, _ = fit(subset, meta["vent_lonlat"][1], source, refined_source=False)
        z = deposit.quantiles(xy, (0.5,))[0].reshape(len(theta), len(r))
        for i, bearing in enumerate(bearings):
            for t in (2.0, 8.0, 16.0, 32.0, 256.0):
                above = np.flatnonzero(z[i] >= np.log(t))
                reach = np.nan
                if len(above) and above[-1] < len(r) - 1:
                    j = above[-1]
                    reach = r[j] + (r[j + 1] - r[j]) * (np.log(t) - z[i, j]) / (z[i, j + 1] - z[i, j])
                rows.append(
                    dict(
                        scenario=scenario,
                        sites=len(subset.xy),
                        bearing_deg=bearing,
                        thickness_cm=t,
                        chart_reach_km=reach,
                        source_rows=int(deposit.local(subset.xy).sum()),
                    )
                )
        print(scenario, flush=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
