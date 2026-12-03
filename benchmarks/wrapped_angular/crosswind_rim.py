"""Measure local turning and radial protrusions around the two historical 128 cm boundaries."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from benchmarks.publication import result_home
from benchmarks.wrapped_angular.crosswind import STUDY, input_path, packet_for
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY, read


def perimeter(field, slug, edition):
    angles = np.arange(0.0, 360.0, 5.0)
    rays = np.column_stack((np.sin(np.deg2rad(angles)), np.cos(np.deg2rad(angles))))
    radii = np.linspace(0.0, 10.0, 51)
    xy = rays[:, None, :] * radii[None, :, None]
    inside = field.quantiles(xy.reshape(-1, 2), (0.5,))[0].reshape(xy.shape[:2]) >= np.log(128.0)
    boundary = []
    counts = np.count_nonzero(inside[:, 1:] != inside[:, :-1], axis=1)
    for row, ray in zip(inside, rays, strict=True):
        hits = np.flatnonzero(row[:-1] & ~row[1:])
        if not row[0] or not len(hits):
            raise ValueError("The vent-connected 128 cm boundary is outside the search range")
        i = hits[0]
        root = brentq(
            lambda r: field.quantiles((ray * r)[None, :], (0.5,))[0, 0] - np.log(128.0),
            radii[i],
            radii[i + 1],
            xtol=1e-5,
        )
        boundary.append(root)
    radius = np.asarray(boundary)
    points = rays * radius[:, None]
    left = points - np.roll(points, 1, axis=0)
    right = np.roll(points, -1, axis=0) - points
    clockwise = -np.rad2deg(
        np.arctan2(left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0], (left * right).sum(axis=1))
    )
    # Departure from the adjacent rays on the same connected contour, in km.
    departure = radius - (np.roll(radius, 3) + np.roll(radius, -3)) / 2
    return pd.DataFrame(
        dict(
            case=slug,
            mode=edition,
            bearing_deg=angles,
            radius_km=radius,
            east_km=points[:, 0],
            north_km=points[:, 1],
            clockwise_turn_deg=clockwise,
            excess_over_adjacent_15_deg_km=departure,
            crossings_first_10_km=counts,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY / "sakurajima-128.csv")
    args = parser.parse_args()
    tables = []
    for r in datasets():
        slug = r["slug"]
        if slug not in ("sakurajima-anei", "sakurajima-bunmei"):
            continue
        _, meta = audited_data(input_path(r))
        for directory in (
            result_home(r) / FAMILY,
            Path("eruptions") / slug / "results/wrapped-source-continuation",
            packet_for(r),
        ):
            field = read(directory / "posterior.npz", meta)
            tables.append(perimeter(field, slug, field.regional.continuation.mode))
    pd.concat(tables, ignore_index=True).to_csv(args.output, index=False)
