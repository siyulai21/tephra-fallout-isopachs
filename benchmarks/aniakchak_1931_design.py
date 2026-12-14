"""Freeze geometry, labels and program choices before fitting Aniakchak T1."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.aniakchak_1931_geodesy import AUDIT, table
from benchmarks.european_airfall import read_csv
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, LOCAL_DIRECTION, directional_support,
)
from src.empirical_isopach.models.wrapped_angular.packet import effective_mode
from src.empirical_isopach.models.wrapped_angular.validation import DESIGNS, buffer_plan, partitions


def classes(data):
    exact = (~data.censored & ~data.reported_minimum).sum()
    intervals = data.interval.sum()
    minima = data.reported_minimum.sum()
    if exact + intervals + minima != len(data.xy):
        raise ValueError("Unreviewed target class")
    return dict(all=len(data.xy), measured=int(exact), intervals=int(intervals), minima=int(minima))


def masks(path):
    data, meta = read_observations(path)
    sites = {i: r["EvidenceID"] for i, r in enumerate(read_csv(path), 2)}
    buffer, _ = buffer_plan(data, meta, path)
    if len(data.xy) != 37 or len(sites) != len(data.xy):
        raise ValueError("Unexpected principal size")

    def group(indices):
        return " ".join(sites[i] for i in sorted(indices))

    for name in DESIGNS:
        counts = Counter()
        for fold, train, test in partitions(data, meta, path, name):
            if train is None or not len(test.xy) or not len(train.xy):
                raise ValueError(f"Missing {name}-{fold}")
            counts.update(test.row_ids)
            excluded = set(data.row_ids) - set(train.row_ids) - set(test.row_ids)
            if not set(train.row_ids).isdisjoint(test.row_ids):
                raise ValueError("Leaked field record")
            yield dict(design=name, fold=fold, buffer_km=f"{buffer:.7f}",
                       **{"train_"+k: v for k, v in classes(train).items()},
                       **{"test_"+k: v for k, v in classes(test).items()},
                       train=group(train.row_ids), test=group(test.row_ids), excluded=group(excluded))
        if name == "geographic" and counts != Counter(data.row_ids):
            raise ValueError("Each observation must occur once in geographic holdouts")


def planned(scenarios, inputs):
    for scenario in scenarios:
        name = scenario["scenario"]
        path = inputs/f"{name}-fitting.csv"
        data, meta = read_observations(path)
        if sha256(path.read_bytes()).hexdigest() != scenario["fitting_sha256"]:
            raise ValueError("Study inputs changed")
        lat = meta["vent_lonlat"][1]
        axis = EarthDomain.wgs84(lat).axis_scale
        points = data.xy*[1./axis, axis]
        radii = np.linalg.norm(points, axis=1)
        angle = np.sort(np.arctan2(*points.T) % (2*np.pi))
        gap = max(np.diff(np.r_[angle, angle[0]+2*np.pi]))
        mode = effective_mode(data.xy, lat, LOCAL_DIRECTION)
        if mode != (CROSSWIND_POLAR if name == "gvp" else LOCAL_DIRECTION):
            raise ValueError(f"Review local slope availability at {name}")
        summary = dict(input=name, measurements=scenario["measured"], intervals=scenario["intervals"],
                       minima=scenario["minima"], inner_km=f"{radii.min():.6f}", outer_km=f"{radii.max():.6f}",
                       bearing_gap_deg=f"{np.rad2deg(gap):.4f}",
                       available_support=f"{directional_support(points):.9f}",
                       fitting_sha256=scenario["fitting_sha256"])
        yield dict(run=name, priority=scenario["priority"], requested=LOCAL_DIRECTION, mode=mode, **summary)
        if name == "principal":
            # The generic origin removes the local directional term. Compare
            # the two coordinates once under an explicitly common continuation.
            yield dict(run="principal-polar", priority="first", requested=CROSSWIND_POLAR,
                       mode=CROSSWIND_POLAR, **summary)


def geometry_files(files, scenarios, inputs):
    plan = list(planned(scenarios, inputs))
    files[AUDIT/"plan.csv"] = table(plan)
    files[AUDIT/"validation-masks.csv"] = table(masks(inputs/"principal-fitting.csv"))


def compile_plan(files, rows, marks, points, vent, output):
    from benchmarks.aniakchak_1931_sensitivity import challenges

    with TemporaryDirectory() as scratch:
        folder = Path(output) if output is not None else Path(scratch)
        scenarios = list(challenges(rows, marks, points, vent, files, folder))
        files[AUDIT/"sensitivity.csv"] = table(scenarios)
        geometry_files(files, scenarios, folder)
    return files
