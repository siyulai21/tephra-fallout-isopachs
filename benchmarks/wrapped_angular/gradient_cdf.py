"""Evaluate the mixture CDF at every saved median, independently of root-finding."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import SOURCE_GRADIENT, TILT_ONLY, source_window
from src.empirical_isopach.models.wrapped_angular.packet import read
from src.empirical_isopach.visualization.deposit_field import polar_nodes, read_grid
from .catalogue import result_home


def evaluate(record, folder):
    data, meta = audited_data(record["path"])
    field = read_grid(folder / "median-grid.npz")
    deposit = read(folder / "posterior.npz", meta)
    if deposit.source is not None:
        raise ValueError("The comparison requires all-site regional fields")
    radii, xy, axis = polar_nodes(data, meta["vent_lonlat"][1], *field.log10_cm.shape)
    np.testing.assert_allclose(radii, field.radii)
    np.testing.assert_allclose(axis, field.axis)
    xy = np.vstack((np.zeros((len(field.angles), 2)), xy))
    values = field.log10_cm.ravel() * np.log(10.)
    residual = np.empty_like(values)
    for start in range(0, len(xy), 256):
        part = slice(start, start + 256)
        residual[part] = abs(deposit.regional.distribution(xy[part]).cdf(values[part]) - .5)
    i, j = np.unravel_index(residual.argmax(), field.log10_cm.shape)
    return dict(slug=record["slug"], mode=deposit.regional.continuation.mode, nodes=len(values),
                maximum_cdf_error=residual.max(), above_1e_8=int(np.sum(residual > 1.e-8)),
                worst_radius_km=radii[i], worst_bearing_deg=np.rad2deg(field.angles[j]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--tilt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for record in sorted(datasets(), key=lambda r: r["slug"]):
        rows.append(evaluate(record, result_home(record)))
        candidate = args.scratch / record["slug"]
        data, meta = audited_data(record["path"])
        axis = EarthDomain.wgs84(meta["vent_lonlat"][1]).axis_scale
        local = source_window(data.xy * [1 / axis, axis]) > 0
        if local.any():
            rows.append(evaluate(record, candidate))
            if rows[-1]["mode"] != SOURCE_GRADIENT:
                raise ValueError("Expected source-gradient candidate")
        if len(np.unique(data.xy[local], axis=0)) >= 3:
            rows.append(evaluate(record, args.tilt / record["slug"]))
            if rows[-1]["mode"] != TILT_ONLY:
                raise ValueError("Expected tilt-only sensitivity fit")
    pd.DataFrame(rows).to_csv(args.output, index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
