"""Replay the pooled and independent source-population crossings of a local isopach."""

import argparse
from copy import copy
from pathlib import Path
import numpy as np
import pandas as pd
from benchmarks.publication import result_home
from src.empirical_isopach.models.wrapped_angular.packet import read
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets


def crossings(record, level, max_radius):
    _, meta = audited_data(record["path"])
    field = read(result_home(record) / "wrapped-angular-covariance" / "posterior.npz", meta)
    theta = np.deg2rad(np.arange(0, 360, 5))
    radius = np.linspace(0, max_radius, 85)
    xy = (radius[None, :, None] * np.stack((np.sin(theta), np.cos(theta)), axis=1)[:, None, :]).reshape(
        -1, 2
    )
    rows = []
    for population in ("pooled", 0, 1):
        dep = copy(field)
        if population != "pooled":
            dep.bank = lambda points: field.bank(points)[population : population + 1]
            dep.params, dep.centres = (
                field.params[population : population + 1],
                field.centres[population : population + 1],
            )
        z = dep.quantiles(xy, (0.5,))[0].reshape(len(theta), len(radius))
        for a, profile in enumerate(z):
            high = np.flatnonzero(profile >= np.log(level))
            reach = np.nan
            if len(high) and high[-1] < len(radius) - 1:
                j = high[-1]
                reach = radius[j] + (radius[j + 1] - radius[j]) * (np.log(level) - profile[j]) / (
                    profile[j + 1] - profile[j]
                )
            rows.append(
                dict(
                    population=str(population),
                    bearing_deg=a * 5,
                    thickness_cm=level,
                    outer_crossing_km=reach,
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True)
    ap.add_argument("--level", required=True, type=float)
    ap.add_argument("--max-radius", required=True, type=float)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    record = next(r for r in datasets() if r["slug"] == args.case)
    crossings(record, args.level, args.max_radius).to_csv(args.output, index=False)
