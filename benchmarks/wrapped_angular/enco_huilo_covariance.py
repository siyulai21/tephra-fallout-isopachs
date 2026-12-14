"""Identify historical sampler labels from covariances, without screening or likelihoods."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from src.empirical_isopach.core.audit import audited_data
from .calibration_occupancy_match import (
    occupancy,
    packet_rows,
    candidates,
    SHAPE_COUNT,
    TOTAL,
    VARIANTS,
)
from .enco_huilo_study import HISTORY
from .enco_tail import archived, cases

EVIDENCE = Path(__file__).resolve().parents[2] / "comparisons/wrapped-angular-covariance/enco-huilo"


def identify(data, field, report):
    table = packet_rows(field, report, True)
    distances = np.full((len(field.groups), VARIANTS), np.nan)
    for j, (covariances, *_) in enumerate(candidates(data, field)):
        rows = np.flatnonzero(table["design"] == j)
        if len(rows):
            actual = np.stack([field.groups[g].covariance.ravel() for g in rows])
            distances[rows] = cdist(actual, covariances, metric="chebyshev")
    # Permit every one of the 225,792 labels before using the stored designs,
    # covariance tolerance, packet order and shape indices.
    _, full, _, result = occupancy(
        table, table["shape"], table["positive"], np.ones(TOTAL, dtype=bool), distances
    )
    if not result["unique"] or result["positive_slots"] != 8192:
        raise ValueError("Cannot uniquely account for all positive rows")
    array = np.column_stack(divmod(full, SHAPE_COUNT)).astype("<i8")
    return dict(
        assignment_hash=sha256(array.tobytes()).hexdigest(),
        slots=len(full),
        distinct=result["full_labels"],
        max_best=result["max_best_match"],
    )


def verify(root):
    records = cases(root)
    with (EVIDENCE / "checks.csv").open(encoding="utf-8") as f:
        expected = {row["slug"]: row for row in csv.DictReader(f)}
    with (EVIDENCE / "populations.csv").open(encoding="utf-8") as f:
        occupied = {
            row["slug"]: int(row["components"])
            for row in csv.DictReader(f)
            if row["population"] == "occupied"
        }
    for name, (digest, native, n, *_) in HISTORY.items():
        case = records[name]
        data, meta = audited_data(case["path"])
        field, _, _, header, _ = archived(case["folder"])
        if (
            digest != meta["input_sha256"]
            or digest != header["input_sha256"]
            or native != header["artifacts_sha256"]["posterior.npz"]
            or n != len(data.xy)
            or data.censored.sum() != 2
        ):
            raise ValueError("Not the historical packet")
        np.testing.assert_array_equal(data.row_ids, header["fit"]["training_rows"])
        result = identify(data, field, header)
        old = expected[name]
        if (
            result["assignment_hash"] != old["assignment_hash"]
            or result["slots"] != int(old["assignments"])
            or result["distinct"] != occupied[name]
        ):
            raise ValueError(f"Independent covariance reconstruction disagrees at {name}")
        yield name, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for slug, row in verify(parser.parse_args().root):
        print(slug, row)
