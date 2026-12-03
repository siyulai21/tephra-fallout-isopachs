"""Direct posterior thicknesses for the discontinuities reported at Pinatubo and Sakurajima."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

from benchmarks.publication import result_home
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.models.wrapped_angular.packet import FAMILY, read


def transect(deposit, angle, radial, regional=False, probability=0.5):
    ray = np.array([np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))])
    points = np.asarray(radial).reshape(-1, 1) * ray
    if regional:
        return np.concatenate(
            [
                deposit.regional.distribution(p).quantile(probability)
                for p in np.array_split(points, max(1, int(np.ceil(len(points) / 96))))
            ]
        )
    return deposit.quantiles(points, (probability,))[0]


def roots(deposit, angle, radial, level, regional=False, probability=0.5):
    def value(r):
        return transect(deposit, angle, r, regional, probability) - np.log(level)

    v = value(radial)
    return [
        brentq(lambda x: value(x).item(), radial[i], radial[i + 1], xtol=1.0e-5)
        for i in np.flatnonzero(np.diff(v >= 0))
    ]


def sections(record, path, label):
    data, meta = audited_data(record["path"])
    dep = read(path, meta)
    rows = []

    def measure(metric, value, **kwargs):
        rows.append(
            dict(
                case=record["slug"],
                model=label,
                input_sha256=meta["input_sha256"],
                metric=metric,
                value=value,
                **kwargs,
            )
        )

    if record["slug"].startswith("pinatubo"):
        r = np.linspace(0, 6, 61)
        v = np.exp(transect(dep, 270.0, r))
        j = v.argmin()
        result = minimize_scalar(
            lambda x: np.exp(transect(dep, 270.0, x)).item(),
            bounds=(r[max(0, j - 1)], r[min(j + 1, len(r) - 1)]),
            method="bounded",
        )
        if result.fun < v[j]:
            radius, lowest = result.x, result.fun
        else:
            radius, lowest = r[j], v[j]
        measure("minimum on inner 6 km west (cm)", lowest, bearing_deg=270.0, radius_km=radius)
        measure("vent thickness (cm)", v[0], radius_km=0.0)
        hits = roots(dep, 270.0, r, 13.0)
        measure("crossings on inner 6 km west", len(hits), level_cm=13.0, bearing_deg=270.0)
        for x in hits:
            measure("inner crossing radius (km)", x, level_cm=13.0, bearing_deg=270.0)
    else:
        # Both a primary-field profile and its regional-only counterpart have
        # the same source, spectrum, coordinates and mixture weights.
        for angle in (12.0, 15.0, 17.5, 20.0, 22.5, 27.5, 30.0, 34.0, 37.5, 45.0, 202.5, 217.5, 225.0, 230.0):
            r = np.linspace(0, 8, 41)
            a = roots(dep, angle, r, 128.0)
            b = roots(dep, angle, r, 128.0, True) if dep.source and dep.source.get("area_km2") else a
            if a and b:
                measure(
                    "outward displacement from local source (km)",
                    a[-1] - b[-1],
                    level_cm=128.0,
                    bearing_deg=angle,
                )
        if record["slug"] == "sakurajima-anei":
            r = np.r_[0.0, np.geomspace(0.25, 190, 72)]
            for angle in (270.0, 90.0):
                for level in (2.0, 4.0, 8.0, 16.0):
                    for probability in (0.25, 0.5, 0.75):
                        hits = roots(dep, angle, r, level, probability=probability)
                        if hits:
                            measure(
                                "outer crossing radius (km)",
                                hits[-1],
                                level_cm=level,
                                bearing_deg=angle,
                                probability=probability,
                            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--posterior", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    record = next(r for r in datasets() if r["slug"] == a.case)
    path = a.posterior or result_home(record) / FAMILY / "posterior.npz"
    pd.DataFrame(sections(record, path, a.label)).to_csv(a.output, index=False)
