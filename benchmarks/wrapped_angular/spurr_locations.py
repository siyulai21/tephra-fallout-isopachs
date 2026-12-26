"""June Crater Peak single-location experiment under the fixed forecast plan."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.report import (
    digest,
    engine_sha256,
    numerical_checks,
    publication_lock,
    validation_digest,
)

ROOT = Path(__file__).resolve().parents[2] / "data"
INPUT = ROOT / "replay/spurr-1992-june-mcgimsey-2001-fitting.csv"
MASKS = ROOT / "audits/spurr-1992/design/masks.csv"
INPUT_HASH = "51144463f9f663c1d815ab31925bed9b7d1fb81d2f496da96f4542316b8aaebf"
MASK_HASH = "33ebf7eefd58d6925ab45fe561af732a31b6d877094a9a5f00114a24baa7b88b"


def planned_folds():
    """Check the frozen labels against an independent all-pairs calculation."""
    if digest(INPUT) != INPUT_HASH or digest(MASKS) != MASK_HASH:
        raise ValueError("New input or design requires separate results")
    data, meta = read_observations(INPUT)
    with INPUT.open(encoding="utf-8-sig") as stream:
        names = {i: row["EvidenceID"] for i, row in enumerate(csv.DictReader(stream), 2)}
    with MASKS.open(encoding="utf-8-sig") as stream:
        masks = [
            r
            for r in csv.DictReader(stream)
            if r["month"] == "june" and r["design"] == "location" and r["fraction"] == "0.25"
        ]
    if len(masks) != 12 or len(data.xy) != 12 or len(set(names.values())) != 12:
        raise ValueError("Expected all 12 June localities")
    distances = cdist(data.xy, data.xy)
    np.fill_diagonal(distances, np.inf)
    buffer = float(np.median(distances.min(axis=1)) / 4)
    order = np.lexsort((data.xy[:, 1], data.xy[:, 0]))
    if distances.min() <= buffer or np.any(data.reported_minimum):
        raise ValueError("Expected 11 distinct training localities and no minimum convention")
    result = []
    for k, (i, mask) in enumerate(zip(order, masks, strict=True)):
        test = data.subset([i])
        train = data.subset(np.arange(len(data.xy)) != i)
        if (
            int(mask["fold"]) != k
            or mask["test"] != names[test.row_ids[0]]
            or mask["train"].split() != sorted(names[j] for j in train.row_ids)
            or mask["excluded"]
            or abs(buffer - float(mask["buffer_km"])) > 5.1e-7
            or abs(distances[i].min() - float(mask["nearest_km"])) > 5.1e-7
        ):
            raise ValueError(f"Location mask mismatch at fold {k}")
        points = train.xy[~train.censored]
        if len(points) < 6 or np.linalg.matrix_rank(points - points.mean(axis=0)) != 2:
            raise ValueError(f"Unsupported training set at fold {k}")
        split = dict(
            fold=k,
            evid=mask["test"],
            train=train.row_ids.tolist(),
            test=test.row_ids.tolist(),
            nearest_km=float(distances[i].min()),
            buffer_km=buffer,
        )
        result.append((train, test, split))
    return meta["vent_lonlat"][1], result


def forecast(train, test, latitude):
    """Predict the whole measurement or joint interval event at one location."""
    _, posterior, rows, diag = fit(train, latitude, target=test)
    if diag["training_rows"] != train.row_ids.tolist() or set(train.row_ids) & set(test.row_ids):
        raise ValueError("The fitted model includes a held-out location")
    obs = posterior.distribution(test.xy, True, test.log_sd)
    cdf = float(rows["cdf"][0])
    logscore = float(rows["log_score"][0])
    median = float(rows["bed_median_cm"][0])
    primary = float(rows["primary_median_cm"][0])
    kind = str(rows["kind"][0])
    limits = [float(np.exp(obs.quantile(q)[0])) for q in (0.025, 0.975)]
    if not (
        np.isfinite(logscore)
        and 0 <= cdf <= 1
        and 0 < limits[0] <= median <= limits[1] < np.inf
        and 0 < primary < np.inf
        and kind in ("point", "upper", "interval")
    ):
        raise ValueError("Invalid distribution for a withheld bed")
    if kind == "upper" and not np.isclose(np.exp(logscore), cdf, atol=1e-12, rtol=1e-9):
        raise ValueError("Upper event probability does not agree with the predictive CDF")
    if kind == "interval":
        top = float(obs.cdf(test.interval_log_upper)[0])
        if not np.isclose(np.exp(logscore), top - cdf, atol=1e-12, rtol=1e-9):
            raise ValueError("The joint interval score does not agree with endpoint probabilities")
    return dict(
        kind=kind,
        cdf=cdf,
        log_score=logscore,
        bed_median_cm=median,
        primary_median_cm=primary,
        bed_interval95_cm=limits,
        checks=numerical_checks(diag),
    )


def validate(path, identity):
    packet = json.loads(path.read_bytes())
    if packet.get("identity") != identity or packet["sha256"] != validation_digest(packet["prediction"]):
        raise ValueError(f"Different or corrupt prediction at {path}")
    return packet["prediction"]


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    with publication_lock(output), using_numerics("accelerated") as backend:
        engine = engine_sha256()
        latitude, splits = planned_folds()
        for train, test, split in splits:
            identity = dict(
                input_sha256=INPUT_HASH,
                masks_sha256=MASK_HASH,
                engine_sha256=engine,
                numerical_backend=backend.name,
                split=split,
            )
            path = output / f"location-{split['fold']:02d}.json"
            if not path.exists():
                result = forecast(train, test, latitude)
                packet = dict(identity=identity, prediction=result, sha256=validation_digest(result))
                staged = path.with_suffix(".part")
                staged.write_text(json.dumps(packet, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                if engine != engine_sha256():
                    raise ValueError("The model source changed while fitting")
                validate(staged, identity)
                staged.replace(path)
            result = validate(path, identity)
            print(split["fold"], split["evid"], result["kind"], result["checks"]["passed"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True, help="Dedicated resumable directory")
    run(cli.parse_args().output)
